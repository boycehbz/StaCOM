"""Convert accepted repaired sequences, retaining both bodies and PCA-12 hands.

The original archive and single-person caches are read-only. Contacts are
recomputed with the delivered hands; no old contact cache is reused.
"""
import argparse
import io
import json
import pickle
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import joblib
import numpy as np
import torch

from mix.paths import DATA_FOLDER
from utils.io import (DATA, SLOTS, NumpyCompatibleUnpickler,
    sha256, write_json, atomic_npz, now)
from preprocessing.core4d.sequences import sequence_split, rigidify_trajectory
from preprocessing.core4d.surface_labels import get_mesh_data
from preprocessing.omomo.compute_contacts import nearest_surface, cache_name
from preprocessing.omomo.convert_smplx import window_starts
from utils.body import HandSMPLXModel


def accepted_indices(path):
    """Read explicit 可用=1 cells; absence is never treated as acceptance."""
    ns = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(path) as book:
        strings = []
        if 'xl/sharedStrings.xml' in book.namelist():
            strings = [''.join(e.itertext()) for e in
                ET.fromstring(book.read('xl/sharedStrings.xml')).findall('m:si', ns)]
        rows = ET.fromstring(book.read('xl/worksheets/sheet1.xml')).findall('.//m:row', ns)
        decoded = []
        for row in rows:
            values = {}
            for cell in row:
                column = ''.join(c for c in cell.attrib['r'] if c.isalpha())
                raw = ''.join(cell.itertext())
                values[column] = strings[int(raw)] if cell.attrib.get('t') == 's' else raw
            decoded.append(values)
    accepted_column = next(k for k, v in decoded[0].items() if v == '可用')
    return {int(row['A']) for row in decoded[1:]
            if row.get(accepted_column) in ('1', '1.0') and row.get('A', '').isdigit()}


def extract_inputs(archive, output):
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            relative = Path(info.filename).relative_to('full_repair_delivery')
            if '..' in relative.parts or relative.is_absolute():
                raise ValueError('Unsafe archive member')
            if info.is_dir() or relative.parts[0] == 'visualizations':
                continue
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            content = z.read(info)
            if target.exists() and target.read_bytes() != content:
                raise ValueError(f'Existing extracted input differs: {target}')
            if not target.exists():
                temporary = target.with_suffix(target.suffix + '.tmp')
                temporary.write_bytes(content)
                temporary.replace(target)


def write_object_mesh(path, meta):
    # Match the Core4D OBJ convention, including vertex order and face winding.
    vertices = np.asarray(meta['obj_verts'])
    faces = np.asarray(meta['obj_faces'])
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError(f'Invalid embedded vertices for {path.name}')
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.dtype.kind not in 'iu'
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError(f'Invalid embedded triangles for {path.name}')
    with io.StringIO() as text:
        np.savetxt(text, vertices, fmt='v %.6f %.6f %.6f')
        np.savetxt(text, faces + 1, fmt='f %d %d %d ')
        content = text.getvalue().encode('ascii')
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f'Existing mesh differs from the repaired annotation: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.obj.tmp')
    temporary.write_bytes(content)
    temporary.replace(path)


@torch.no_grad()
def decode_sequence(smpl, sequence, hands, device, chunk=32):
    frames = sequence['frames']
    pose = np.stack([[np.asarray(f[str(p)]['pose'], np.float32)[:66]
                      for p in range(2)] for f in frames])
    betas = np.stack([[f[str(p)]['betas'] for p in range(2)] for f in frames]).astype(np.float32)
    trans = np.stack([[f[str(p)]['trans'] for p in range(2)] for f in frames]).astype(np.float32)
    expanded = []
    for side, key in enumerate(('left_hand_pose', 'right_hand_pose')):
        coefficient = np.asarray(hands[key], np.float32)
        if coefficient.shape != (len(frames), 2, 12):
            raise ValueError(f'Hand/body frame count mismatch: {coefficient.shape}')
        components = smpl.repaired_hand_components[side, :12]
        mean = smpl.hand_mean[side].cpu().numpy()
        expanded.append(coefficient @ components + mean)
    pose = np.concatenate((pose, *expanded), -1)
    if not all(np.isfinite(a).all() for a in (pose, betas, trans)):
        raise ValueError('Nonfinite human parameters')
    flat = [torch.from_numpy(a.reshape(-1, a.shape[-1])).to(device) for a in (betas, pose, trans)]
    dominant = smpl.model.lbs_weights.argmax(-1)
    feet = [((dominant == ankle) | (dominant == toe)).nonzero().flatten()
            for ankle, toe in ((7, 10), (8, 11))]
    native, auxiliary, sole = [], [], []
    for start in range(0, len(flat[0]), chunk):
        out = smpl.output(*(a[start:start+chunk] for a in flat))
        native.append(out.joints.cpu().numpy())
        auxiliary.append(smpl.auxiliary_joints(out).cpu().numpy())
        sole.append(torch.stack([out.vertices[:, ids, 1].amin(-1) for ids in feet], -1).cpu().numpy())
    return dict(pose=pose, betas=betas, trans=trans,
                native_joints=np.concatenate(native).reshape(len(frames), 2, -1, 3),
                joints=np.concatenate(auxiliary).reshape(len(frames), 2, 66, 3),
                gt_sole_height=np.concatenate(sole).reshape(len(frames), 2, 2))


def prepare(args):
    torch.set_num_threads(2)
    source = DATA_FOLDER / 'Core4D_repaired'
    archive = args.archive
    if archive is None and not (source / 'train_repaired.pkl').is_file():
        archive = DATA_FOLDER / 'Core4D_repaired.zip'
    if archive is not None:
        extract_inputs(archive, source)
    metadata_path = source / 'train_metadata.json'
    if not metadata_path.is_file():
        legacy_index = DATA_FOLDER / 'CORE4D_real/annot/train_metadata.json'
        if not legacy_index.is_file():
            raise FileNotFoundError(
                f'Missing Core4D recording index: place the original train_metadata.json at {metadata_path}')
        temporary = metadata_path.with_suffix('.json.tmp')
        temporary.write_bytes(legacy_index.read_bytes())
        temporary.replace(metadata_path)
        print(f'Copied Core4D recording index to {metadata_path}', flush=True)
    accepted = accepted_indices(source / 'real_repaire_stastic.xlsx')
    aggregate = json.loads((source / 'aggregate_manifest.json').read_text())
    statuses = {int(r['sequence_id'].split('_')[-1]): r['aggregate_status'] for r in aggregate['records']}
    selected = sorted(i for i in accepted if statuses[i] == 'human_and_object_repaired')
    hands_hashes = {f'real_{i:04d}': sha256(source/'official_hands_refined'/f'real_{i:04d}.npz') for i in selected}
    raw_hashes = {name: sha256(source/name) for name in
                  ('train_repaired.pkl', 'aggregate_manifest.json', 'real_repaire_stastic.xlsx')}
    identity = dict(repaired_files_sha256=raw_hashes, selected_hands_sha256=hands_hashes,
                    sequence_metadata_sha256=sha256(metadata_path),
                    body_model_sha256=sha256(DATA_FOLDER / 'SMPLX_NEUTRAL.pkl'),
                    script_sha256=sha256(Path(__file__)), threshold_m=args.threshold_cm / 100,
                    window=120, train_stride=60, seed=42)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    identity_path = root / 'preparation_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Preparation identity changed; use a new output directory')
    write_json(identity_path, identity)
    if (root / 'status.json').exists() and json.loads((root/'status.json').read_text()).get('status') == 'complete':
        print('DATA_ALREADY_COMPLETE', root, flush=True)
        return
    with (source / 'train_repaired.pkl').open('rb') as stream:
        sequences = NumpyCompatibleUnpickler(stream).load()
    metadata = json.loads(metadata_path.read_text())['sequences']
    if len(sequences) != len(metadata) or len(sequences) != 645:
        raise ValueError('Source metadata indexing mismatch')
    rejected = {f'real_{i:04d}': ('manual_not_accepted' if i not in accepted else statuses[i])
                for i in range(len(sequences)) if i not in selected}
    smpl = HandSMPLXModel(args.device).eval()
    with (DATA_FOLDER / 'SMPLX_NEUTRAL.pkl').open('rb') as stream:
        body_parameters = pickle.load(stream, encoding='latin1')
    smpl.repaired_hand_components = np.stack([
        body_parameters['hands_componentsl'], body_parameters['hands_componentsr']]).astype(np.float32)
    windows = {split: [] for split in ('train', 'calibration', 'evaluation')}
    groups = {s: [] for s in windows}
    meshes, mesh_cache, records = {}, {}, []
    (root / 'annot').mkdir(exist_ok=True)
    for ordinal, index in enumerate(selected):
        sequence = sequences[index]
        name = f'real_{index:04d}'
        meta = sequence['meta']
        if meta['obj_name'] != metadata[index]['obj_name'] or len(sequence['frames']) != metadata[index]['frames']:
            raise ValueError('Repaired/source metadata identity mismatch: ' + name)
        hands_path = source / 'official_hands_refined' / (name + '.npz')
        relative = 'mesh/' + Path(meta['obj_path']).name
        target = root / relative
        if relative not in meshes:
            write_object_mesh(target, meta)
            meshes[relative] = dict(sha256=sha256(target), source=f'train_repaired.pkl:{name}/meta')
        # Only tiny numerical rotation drift is accepted; record the SO(3)
        # projection explicitly rather than silently treating a nonrigid R as rigid.
        trajectory, rotation_report = rigidify_trajectory(
            np.stack([f['obj_pose'] for f in sequence['frames']]), policy='project')
        if rotation_report['max_orthogonality_error'] > .005:
            raise ValueError('Repaired trajectory has substantial nonrigid rotation: ' + name)
        sequence_cache = root / 'sequences' / (name + '.npz')
        if sequence_cache.exists():
            with np.load(sequence_cache) as z:
                arrays = {k: z[k].copy() for k in z.files}
        else:
            with np.load(hands_path, allow_pickle=False) as hands:
                arrays = decode_sequence(smpl, sequence, hands, args.device)
            _, mesh = get_mesh_data(root, relative, mesh_cache)
            palms = arrays['native_joints'][:, :, [28, 43]]
            distance, vertices, points, normals = nearest_surface(palms.reshape(-1, 4, 3), trajectory, mesh)
            arrays.update(obj_pose=trajectory, contact_points=points.reshape(-1, 2, 2, 3).astype(np.float32),
                          contact_normals=normals.reshape(-1, 2, 2, 3).astype(np.float32),
                          contact_valid=(distance <= identity['threshold_m']).reshape(-1, 2, 2).astype(np.float32),
                          contact_distances=distance.reshape(-1, 2, 2).astype(np.float32))
            atomic_npz(sequence_cache, **arrays)
        group = metadata[index]['name']
        split = sequence_split(group)
        groups[split].append(group)
        length = len(trajectory)
        starts = window_starts(length, 120, 60 if split == 'train' else 120)
        for start in starts:
            end = min(start + 120, length)
            frames = [dict(obj_pose=trajectory[t], **{
                f'person{p}': dict(pose=arrays['pose'][t, p], betas=arrays['betas'][t, p],
                                  trans=arrays['trans'][t, p], gender=-1)
                for p in range(2)}) for t in range(start, end)]
            row = dict(meta=dict(seq_name=group, source_id=name, source_index=index,
                source_start=start, source_end=end, source_length=length,
                obj_name=meta['obj_name'], obj_path=relative, hand_source='refined_official_PCA12'), frames=frames)
            wi = len(windows[split])
            windows[split].append(row)
            atomic_npz(root / 'contacts' / split / 'contacts_5cm' / cache_name(wi, row),
                points=arrays['contact_points'][start:end], normals=arrays['contact_normals'][start:end],
                valid=arrays['contact_valid'][start:end], distances=arrays['contact_distances'][start:end],
                slot_order=np.asarray(SLOTS), seq_name=np.asarray(group), source_start=np.asarray(start))
        records.append(dict(source_id=name, source_group=group, split=split, frames=length,
            windows=len(starts), object=meta['obj_name'], hands_sha256=hands_hashes[name],
            sequence_cache_sha256=sha256(sequence_cache), rotation=rotation_report,
            valid_rate=arrays['contact_valid'].mean((0, 1)).tolist()))
        if ordinal % 10 == 0 or ordinal + 1 == len(selected):
            print(json.dumps(dict(event='data', prepared=ordinal+1, total=len(selected), source_id=name)), flush=True)
            write_json(root / 'status.json', dict(status='preparing', prepared=ordinal+1, total=len(selected), time=now()))
    for split, rows in windows.items():
        if not rows:
            raise ValueError('Empty split: ' + split)
        joblib.dump(rows, root / f'annot/{split}.pkl', compress=3)
    for a in groups:
        for b in groups:
            if a != b and set(groups[a]) & set(groups[b]):
                raise ValueError('Source sequence leakage')
    manifest = dict(status='complete', format_version='core4d_repaired_double_v1',
        **{k: v for k, v in identity.items() if k != 'body_model_sha256'},
        slot_order=SLOTS, fps=30, fps_source='explicit 30 FPS CORE4D experiment convention',
        body_transfer_version='repaired_native_smplx_official_hands_v1',
        hand_pose_policy='PCA12 @ official SMPL-X components + nonflat model mean; stored absolute AA',
        body_model_sha256={'SMPLX_NEUTRAL': identity['body_model_sha256']},
        split_source_groups=groups, meshes=meshes, manual_accepted=len(accepted), selected=len(selected),
        rejected=rejected, records=records, source_annotation=str(source / 'train_repaired.pkl'),
        source_annotation_sha256=raw_hashes['train_repaired.pkl'],
        acceptance_sheet_sha256=raw_hashes['real_repaire_stastic.xlsx'],
        annotation_sha256={s: sha256(root / f'annot/{s}.pkl') for s in windows},
        split_windows={s: len(v) for s, v in windows.items()}, created_at=now())
    write_json(root / 'conversion_manifest.json', manifest)
    write_json(root / 'contacts/cache_manifest.json', dict(status='complete', slot_order=SLOTS,
        conversion_manifest_sha256=sha256(root / 'conversion_manifest.json'),
        threshold_m=identity['threshold_m'], processing_version='repaired_official_hands_raw_5cm_v1',
        reference='native palms 28/43 with refined official hands; nearest object mesh vertex'))
    write_json(root / 'status.json', dict(status='complete', selected=len(selected),
        split_sequences={k: len(v) for k, v in groups.items()}, split_windows=manifest['split_windows'], time=now()))
    print('DATA_COMPLETE ' + json.dumps(manifest['split_windows']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='Extract this archive explicitly (default: use data/Core4D_repaired/)')
    parser.add_argument('--output', type=Path, default=DATA)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threshold-cm', type=float, default=5.)
    prepare(parser.parse_args())


if __name__ == '__main__':
    main()
