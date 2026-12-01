"""Export prepared InterVLA object sequences to the MIX demo input format."""
import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch

from mix.paths import DATA_FOLDER
from .common import DEMO_ROOT, PREPARED_ROOT, downsample_30_to_15, fresh_directory, sha256, write_json
from .prepare import load_native_models


@torch.no_grad()
def scene_floor(frames, models):
    heights = []
    for actor in ('person0', 'person1'):
        person = [frame[actor] for frame in frames]
        model = models[person[0]['gender'].lower()]
        for start in range(0, len(person), 32):
            chunk = person[start:start + 32]
            pose, betas, trans = [
                torch.from_numpy(np.stack([frame[key] for frame in chunk]))
                for key in ('pose', 'betas', 'trans')]
            vertices = model(betas=betas, global_orient=pose[:, :3], body_pose=pose[:, 3:],
                             transl=trans).vertices
            heights.extend(vertices[:, :, 1].amin(dim=1).tolist())
    return float(np.quantile(heights, .05))


def export(args):
    source = Path(args.dataset_root).resolve()
    output = fresh_directory(args.output_root)
    manifest = json.loads((source / 'conversion_manifest.json').read_text())
    rows = joblib.load(source / 'annot' / f'{args.split}.pkl')
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row['meta']['seq_name']].append((index, row))
    selected = sorted(groups.items())
    if args.distinct_objects:
        seen = set()
        unique = []
        for name, parts in selected:
            obj = parts[0][1]['meta']['obj_name']
            if obj not in seen:
                unique.append((name, parts))
                seen.add(obj)
        selected = unique
    if args.limit:
        selected = selected[:args.limit]
    models = load_native_models(args.model_root, 'cpu')
    records = []
    for name, parts in selected:
        parts.sort(key=lambda item: item[1]['meta']['source_start'])
        first = parts[0][1]
        length = first['meta']['source_length']
        frame_map = {}
        for _, row in parts:
            start = row['meta']['source_start']
            for offset, frame in enumerate(row['frames']):
                frame_map[start + offset] = frame
        if sorted(frame_map) != list(range(length)):
            raise ValueError(f'Missing InterVLA frames for {name}')
        trajectory = np.stack([frame_map[index]['obj_pose'] for index in range(length)]).astype(np.float32)
        trajectory = downsample_30_to_15(trajectory)
        mesh_rel = first['meta']['obj_path']
        mesh_source = source / mesh_rel
        sequence = f'{name}_{first["meta"]["obj_name"]}'
        directory = output / sequence
        directory.mkdir(parents=True)
        mesh_destination = directory / 'mesh.obj'
        shutil.copy2(mesh_source, mesh_destination)
        np.save(directory / 'trajectory.npy', trajectory)
        gt = _load_contacts(source, parts, length, args.split)
        gt = {key: downsample_30_to_15(value) if value.ndim > 0 and len(value) == length else value for key, value in gt.items()}
        np.savez_compressed(directory / 'gt_contacts.npz', **gt)
        ground = scene_floor([frame_map[i] for i in range(0, length, 2)], models)
        info = dict(mesh='mesh.obj', mesh_sha256=sha256(mesh_destination), trajectory='trajectory.npy',
            trajectory_sha256=sha256(directory / 'trajectory.npy'), gt_contacts='gt_contacts.npz',
            physical_hz=15, source_fps=manifest['fps'], ground_height_m=ground,
            ground_estimate='5th percentile of native SMPL body minimum heights, both actors',
            object=first['meta']['obj_name'], source_sequence=name, source_split=args.split,
            source_collection='InterVLA', official_split=first['meta']['source_split'],
            source_dataset=str(source), contact_threshold_m=manifest['threshold_m'])
        write_json(directory / 'manifest.json', info)
        records.append(dict(sequence=sequence, object=info['object'], frames=len(trajectory),
            source_sequence=name, manifest=f'{sequence}/manifest.json'))
    write_json(output / 'manifest.json', dict(status='complete', source_dataset=str(source), split=args.split,
        source_conversion_manifest_sha256=sha256(source / 'conversion_manifest.json'), records=records))
    print(json.dumps(dict(output=str(output), sequences=len(records)), indent=2))


def _load_contacts(source, parts, length, split):
    keys = ('points', 'distances', 'indices', 'valid', 'palm_positions')
    values = {}
    for index, row in parts:
        cache = source / 'contacts' / split / 'contacts_10cm'
        stem = Path(row['meta']['obj_path']).stem
        path = cache / f'{stem}_seq{index:05d}.npz'
        with np.load(path, allow_pickle=False) as data:
            start, end = row['meta']['source_start'], row['meta']['source_end']
            for key in keys:
                if key not in values:
                    values[key] = np.empty((length,) + data[key].shape[1:], dtype=data[key].dtype)
                values[key][start:end] = data[key]
    merged = values
    if len(merged['points']) != length:
        raise ValueError(f'Contact cache length mismatch: {len(merged["points"])} != {length}')
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=PREPARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEMO_ROOT)
    parser.add_argument('--split', choices=('train', 'calibration', 'evaluation'), default='evaluation')
    parser.add_argument('--limit', type=int, default=7)
    parser.add_argument('--distinct-objects', action='store_true', help='Select one sequence per object')
    parser.add_argument('--model-root', type=Path, default=DATA_FOLDER)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('--limit must be non-negative')
    export(args)


if __name__ == '__main__':
    main()
