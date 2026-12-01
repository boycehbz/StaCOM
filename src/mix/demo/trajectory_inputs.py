"""Read meshes and rigid object trajectories for the motion video CLI."""
import json
import os
import re
from pathlib import Path

import numpy as np

from mix.demo.smooth_trajectory import HZ
from utils.storage import sha256, validate_trajectory


def file_trajectory(mesh, trajectory, ground_height=0.0):
    mesh, trajectory = Path(os.path.abspath(mesh)), Path(os.path.abspath(trajectory))
    for path in (mesh, trajectory):
        if not path.is_file():
            raise ValueError(f'Input file does not exist: {path}')
    if not np.isfinite(ground_height):
        raise ValueError('Ground height must be finite')
    sequence = trajectory.stem
    if sequence == 'trajectory' and trajectory.parent.name:
        sequence = trajectory.parent.name
    if mesh.stem in ('', '.', '..') or sequence in ('', '.', '..'):
        raise ValueError('Use a mesh and trajectory with valid output names')
    return dict(object=mesh.stem, source_id=sequence, directory=trajectory.parent, mesh=mesh,
                spec=dict(trajectory=trajectory.name, physical_hz=HZ, ground_height_m=ground_height))


def trajectory_records(source):
    records = []
    root = Path(source)
    directories = sorted({p.parent for pattern in ('*/manifest.json', '*/trajectory.npy')
                          for p in root.glob(pattern)})
    for directory in directories:
        manifest = directory / 'manifest.json'
        if not manifest.is_file():
            meshes = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == '.obj']
            if len(meshes) != 1:
                raise ValueError(f'Expected one OBJ beside {directory}/trajectory.npy; select the files with --mesh and --trajectory')
            records.append(file_trajectory(meshes[0], directory / 'trajectory.npy'))
            continue
        spec = json.loads(manifest.read_text())
        if not {'mesh', 'mesh_sha256', 'ground_height_m', 'physical_hz'}.issubset(spec):
            raise ValueError(f'{manifest} is not a trajectory manifest. Pass the collection containing the sequence directories.')
        mesh = manifest.parent / spec['mesh']
        # Older OMOMO and InterVLA exports encode the mesh scale in its filename.
        name = spec.get('object') or re.sub(r'_s\d+(?:\.\d+)?$', '', mesh.stem)
        if not name or name in ('.', '..') or Path(name).name != name:
            raise ValueError(f'Invalid object name in {manifest}: {name!r}')
        records.append(dict(object=name, source_id=manifest.parent.name, directory=manifest.parent,
                            mesh=mesh.resolve(), spec=spec))
    if not records:
        raise ValueError(f'No trajectories in {source}. Expected <sequence>/trajectory.npy with an OBJ, or <sequence>/manifest.json.')
    return records


def load_trajectory(row, include_gt):
    directory, spec = row['directory'], row['spec']
    trajectory = directory / spec.get('trajectory', 'trajectory.npy')
    if spec['physical_hz'] != HZ or ('mesh_sha256' in spec and sha256(row['mesh']) != spec['mesh_sha256']):
        raise ValueError(f'Unexpected timebase or mesh for {directory}')
    if 'trajectory_sha256' in spec and sha256(trajectory) != spec['trajectory_sha256']:
        raise ValueError(f'Trajectory checksum mismatch for {trajectory}')
    pose = validate_trajectory(np.load(trajectory, allow_pickle=False))
    data = dict(obj_pose=pose)
    if include_gt:
        with np.load(directory / spec['gt_contacts'], allow_pickle=False) as labels:
            points = labels['points'].astype(np.float32)
            valid = labels['valid'].astype(np.float32)
        if (valid.shape != (len(pose), 2, 2) or points.shape != (*valid.shape, 3)
                or not np.isfinite(points).all() or not np.isin(valid, [0, 1]).all()):
            raise ValueError(f'Invalid four-hand GT contacts for {directory}')
        data.update(contact_points=points, contact_valid=valid)
    return data
