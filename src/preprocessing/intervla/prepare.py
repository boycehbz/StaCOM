"""Convert InterVLA samples to a portable, metre-scale contact dataset.

The source archive stores SMPL parameters and object meshes in the native
InterVLA convention. This adapter preserves the source body and object
parameters, converts OBJ meshes from millimetres to metres, selects the
moving object with the strongest native hand interaction, and writes the same
120-frame window layout used by the double contact experiments.
"""
import argparse
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

from mix.paths import DATA_FOLDER
from preprocessing.omomo.convert_smplx import window_starts
from utils.smplx.body_models import SMPL

from .common import (PREPARED_ROOT, RAW_ROOT, SLOTS, fresh_directory, object_motion,
                     rigid_pose, sample_folder, sha256, write_json)


SPLITS = {'train': 'train', 'val': 'calibration', 'test': 'evaluation'}


def load_native_models(model_root, device):
    models = {}
    for gender in ('male', 'female', 'neutral'):
        path = Path(model_root) / f'SMPL_{gender.upper()}.pkl'
        if not path.is_file():
            raise FileNotFoundError(f'Missing InterVLA native body model: {path}')
        models[gender] = SMPL(str(path), gender=gender).to(device).eval()
    return models


@torch.no_grad()
def native_palms(models, person_rows, device):
    palms = []
    for row in person_rows:
        gender = str(row['gender']).lower()
        if gender not in models:
            raise ValueError(f'Unsupported InterVLA gender: {gender}')
        model = models[gender]
        length = len(row['transl'])
        betas = np.broadcast_to(np.asarray(row['betas'], dtype=np.float32).reshape(1, 10), (length, 10)).copy()
        body_pose = np.asarray(row['body_pose'], dtype=np.float32).reshape(length, 69)
        output = model(
            betas=torch.from_numpy(betas).to(device),
            global_orient=torch.from_numpy(np.asarray(row['global_orient'], dtype=np.float32)).to(device),
            body_pose=torch.from_numpy(body_pose).to(device),
            transl=torch.from_numpy(np.asarray(row['transl'], dtype=np.float32)).to(device),
            return_verts=False,
        )
        palms.append(output.joints[:, [22, 23]].cpu().numpy().astype(np.float32))
    return np.stack(palms, axis=1)


def mesh_and_tree(source, name, scale):
    path = Path(source) / 'object_mesh' / f'{name}.obj'
    if not path.is_file():
        raise FileNotFoundError(path)
    mesh = trimesh.load(path, force='mesh', process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float32) * (0.001 * scale)
    if not vertices.size or not np.isfinite(vertices).all():
        raise ValueError(f'Invalid InterVLA mesh: {path}')
    return path, mesh, vertices, cKDTree(vertices)


def contact_geometry(palms, pose, tree, vertices):
    rotation = pose[:, :3, :3]
    translation = pose[:, :3, 3]
    flat_palms = np.asarray(palms).reshape(len(pose), 4, 3)
    local = np.einsum('tji,thj->thi', rotation, flat_palms - translation[:, None, :])
    distances, indices = tree.query(local.reshape(-1, 3), k=1)
    distances = distances.reshape(len(pose), 4).astype(np.float32)
    indices = indices.reshape(len(pose), 4)
    local_points = vertices[indices]
    points = np.einsum('tij,thj->thi', rotation, local_points) + translation[:, None, :]
    return distances.reshape(len(pose), 2, 2), indices.reshape(len(pose), 2, 2), points.reshape(len(pose), 2, 2, 3)


def choose_target(objects, source, palms, threshold_m):
    names = [str(value) for value in objects['object_names']]
    scales = np.asarray(objects.get('mesh_scale', np.ones(len(names))), dtype=np.float64).reshape(-1)
    candidates = []
    geometry = {}
    for index, name in enumerate(names):
        scale = float(scales[index])
        path, mesh, vertices, tree = mesh_and_tree(source, name, scale)
        pose = rigid_pose(objects['rot'][:, index], objects['transl'][:, index])
        movement = object_motion(pose, trimesh.Trimesh(vertices=vertices, faces=mesh.faces, process=False))
        distances, indices, points = contact_geometry(palms, pose, tree, vertices)
        valid = distances <= threshold_m
        contact_frames = int(valid.any((1, 2)).sum())
        hand_frames = int(valid.sum())
        geometry[name] = dict(motion_m=movement, contact_frames=contact_frames, hand_contact_frames=hand_frames)
        if movement >= .02 and contact_frames >= 10:
            candidates.append((contact_frames, hand_frames, movement, index, path, mesh, vertices, tree, pose, distances, indices, points))
    if not candidates:
        return None, dict(method='no_moving_contact_object', geometry=geometry)
    target = max(candidates, key=lambda value: value[:3])
    return target, dict(method='native_hand_contact_and_object_motion', geometry=geometry)


def export_mesh(path, destination, scale):
    mesh = trimesh.load(path, force='mesh', process=False)
    mesh.apply_scale(.001 * scale)
    destination.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(destination)
    return dict(source=str(path.resolve()), source_sha256=sha256(path), scale_m=.001 * scale,
                sha256=sha256(destination), vertices=len(mesh.vertices), extent_m=mesh.extents.tolist())


def prepare(args):
    source = Path(args.source_root).resolve()
    output = fresh_directory(args.output_root)
    (output / 'annot').mkdir()
    (output / 'mesh').mkdir()
    (output / 'contacts').mkdir()
    split_file = source / 'split_seqs.json'
    split_map = json.loads(split_file.read_text())
    models = load_native_models(args.model_root, args.device)
    source_ids = [(split, sample_id) for split, ids in split_map.items() for sample_id in ids]
    if args.max_samples is not None:
        source_ids = source_ids[:args.max_samples]
    windows = {split: [] for split in ('train', 'calibration', 'evaluation')}
    groups = defaultdict(set)
    mesh_records, sequence_records = {}, []
    counts = Counter()
    contact_threshold = args.threshold_cm / 100.
    for ordinal, (source_split, sample_id) in enumerate(source_ids):
        name = sample_folder(sample_id)
        folder = source / 'samples' / name
        try:
            objects = dict(np.load(folder / 'objects.npz', allow_pickle=False))
            times = np.asarray(objects['time_seconds'], dtype=np.float64)
            if len(times) < args.minimum_length or not np.isfinite(times).all():
                raise ValueError('invalid_time')
            if not np.allclose(np.diff(times), 1. / args.fps, atol=2e-4):
                raise ValueError('invalid_time_step')
            people = [dict(np.load(folder / f'smpl_P{i}.npz', allow_pickle=False)) for i in (1, 2)]
            for person in people:
                for key in ('body_pose', 'betas', 'gender', 'global_orient', 'transl'):
                    if key not in person:
                        raise ValueError(f'missing_{key}')
                if len(person['transl']) != len(times):
                    raise ValueError('person_length_mismatch')
            palms = native_palms(models, people, args.device)
            target, selection = choose_target(objects, source, palms, contact_threshold)
            if target is None:
                raise ValueError('no_moving_contact_object')
            _, _, _, tree, pose, distances, indices, points = target[4:]
            target_index = target[3]
            target_name = str(objects['object_names'][target_index])
            scale = float(np.asarray(objects.get('mesh_scale', np.ones(len(objects['object_names']))))[target_index])
            mesh_source = source / 'object_mesh' / f'{target_name}.obj'
            mesh_rel = f'mesh/{target_name}_s{scale:g}.obj'
            if mesh_rel not in mesh_records:
                mesh_records[mesh_rel] = export_mesh(mesh_source, output / mesh_rel, scale)
            target_split = 'train' if source_split == 'train' else 'calibration' if source_split == 'val' else 'evaluation'
            scene = name.split('_', 1)[0]
            grouped = _grouped_split(scene, args.seed)
            if grouped != target_split:
                target_split = grouped
            frames = []
            for frame_index in range(len(times)):
                frame = {'person0': _person_frame(people[0], frame_index), 'person1': _person_frame(people[1], frame_index),
                         'obj_pose': pose[frame_index]}
                frames.append(frame)
            starts = window_starts(len(frames), args.window, args.train_stride if target_split == 'train' else args.eval_stride)
            source_index = len([row for row in sequence_records if not row.get('rejected')])
            split_dir = output / 'contacts' / target_split / 'contacts_10cm'
            split_dir.mkdir(parents=True, exist_ok=True)
            for window_index, start in enumerate(starts):
                end = min(start + args.window, len(frames))
                row = dict(meta=dict(seq_name=name, source_id=str(sample_id), source_index=source_index,
                    source_start=start, source_end=end, source_length=len(frames), window=window_index,
                    obj_path=mesh_rel, obj_name=target_name, object_scale=scale, source_split=source_split,
                    grouped_split=target_split, coordinate_system='InterVLA_world_metres_y_up',
                    body_model='native gendered SMPL; all 23 body joints', fps=args.fps), frames=frames[start:end])
                windows[target_split].append(row)
                cache_name = f'{Path(mesh_rel).stem}_seq{len(windows[target_split])-1:05d}.npz'
                np.savez_compressed(split_dir / cache_name,
                    points=points[start:end], distances=distances[start:end], indices=indices[start:end],
                    valid=(distances[start:end] <= contact_threshold).astype(np.float32),
                    palm_positions=palms[start:end], slot_order=np.asarray(SLOTS),
                    threshold_m=np.asarray(contact_threshold), seq_name=np.asarray(name),
                    source_start=np.asarray(start))
            groups[target_split].add(scene)
            counts[target_name] += 1
            sequence_records.append(dict(name=name, source_id=str(sample_id), split=target_split,
                object=target_name, windows=len(starts), length=len(frames), target_selection=selection))
        except Exception as error:
            target_split = SPLITS.get(source_split, 'evaluation')
            sequence_records.append(dict(name=name, source_id=str(sample_id), split=target_split,
                rejected=True, reason=str(error)))
        if (ordinal + 1) % 100 == 0 or ordinal + 1 == len(source_ids):
            write_json(output / 'status.json', dict(status='preparing', processed=ordinal + 1, total=len(source_ids)))
            print(f'Processed {ordinal + 1}/{len(source_ids)} InterVLA samples', flush=True)
    if not args.max_samples and not all(windows.values()):
        raise RuntimeError(f'InterVLA conversion produced an empty split: { {key: len(value) for key, value in windows.items()} }')
    annotation_sha256 = {}
    for split, rows in windows.items():
        with (output / 'annot' / f'{split}.pkl').open('wb') as stream:
            pickle.dump(rows, stream, protocol=5)
        annotation_sha256[split] = sha256(output / 'annot' / f'{split}.pkl')
    manifest = dict(status='complete', format_version='intervla_native_smpl_contact10_v1', source_root=str(source),
        source_split_sha256=sha256(split_file), source_archive='data/intervla/InterVLA_dataset.zip', output_root=str(output),
        slot_order=SLOTS, window=args.window, train_stride=args.train_stride, eval_stride=args.eval_stride,
        fps=args.fps, threshold_m=contact_threshold, coordinate_system='InterVLA source world coordinates; OBJ millimetres scaled to metres',
        body_model='gendered SMPL; native body parameters preserved', native_model_root=str(Path(args.model_root).resolve()),
        split_windows={key: len(value) for key, value in windows.items()}, selected_objects=dict(counts),
        source_samples=len(source_ids), converted_samples=sum(not row.get('rejected') for row in sequence_records),
        rejected_samples=sum(row.get('rejected', False) for row in sequence_records), sequences=sequence_records,
        meshes=mesh_records, annotation_sha256=annotation_sha256,
        split_source_groups={key: sorted(value) for key, value in groups.items()}, script_sha256=sha256(Path(__file__)))
    write_json(output / 'conversion_manifest.json', manifest)
    write_json(output / 'status.json', dict(status='complete', split_windows=manifest['split_windows'],
        converted_samples=manifest['converted_samples'], rejected_samples=manifest['rejected_samples']))
    print(json.dumps({key: manifest[key] for key in ('converted_samples', 'rejected_samples', 'split_windows')}, indent=2))


def _person_frame(row, index):
    pose = np.concatenate([np.asarray(row['global_orient'][index], dtype=np.float32).reshape(3),
                           np.asarray(row['body_pose'][index], dtype=np.float32).reshape(69)])
    return dict(pose=pose, betas=np.asarray(row['betas'], dtype=np.float32).reshape(10),
                trans=np.asarray(row['transl'][index], dtype=np.float32), gender=str(row['gender']),
                source_gender=str(row['gender']), model='native_gendered_SMPL')


def _grouped_split(scene, seed):
    import hashlib
    value = int(hashlib.sha256(f'{seed}:{scene}'.encode()).hexdigest()[:8], 16) % 100
    return 'train' if value < 80 else 'calibration' if value < 90 else 'evaluation'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=RAW_ROOT)
    parser.add_argument('--output-root', type=Path, default=PREPARED_ROOT)
    parser.add_argument('--model-root', type=Path, default=DATA_FOLDER)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--window', type=int, default=120)
    parser.add_argument('--train-stride', type=int, default=60)
    parser.add_argument('--eval-stride', type=int, default=120)
    parser.add_argument('--fps', type=float, default=30.)
    parser.add_argument('--threshold-cm', type=float, default=10.)
    parser.add_argument('--minimum-length', type=int, default=30)
    parser.add_argument('--max-samples', type=int)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.window < 1 or not 1 <= args.train_stride <= args.window or not 1 <= args.eval_stride <= args.window:
        parser.error('window and strides must be positive and fit the window')
    if args.threshold_cm != 10.:
        parser.error('InterVLA contact preparation currently uses a fixed 10 cm threshold')
    prepare(args)


if __name__ == '__main__':
    main()
