"""Shared paths and small helpers for the InterVLA adapter."""
import hashlib
import json
from pathlib import Path

import numpy as np

from mix.paths import ROOT


SLOTS = ['person0_left', 'person0_right', 'person1_left', 'person1_right']
RAW_ROOT = ROOT / 'data/intervla/raw'
PREPARED_ROOT = ROOT / 'data/intervla/geometry_contact10'
DEMO_ROOT = ROOT / 'data/demo_inputs/intervla'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def fresh_directory(path):
    path = Path(path).resolve()
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty directory: {path}')
    path.mkdir(parents=True, exist_ok=True)
    return path


def sample_folder(sample_id):
    number, repeat = str(sample_id).split('_', 1)
    return f'{int(number):06d}_{int(repeat):02d}'


def rigid_pose(rotation, translation):
    rotation = np.asarray(rotation, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64)
    if rotation.ndim != 3 or rotation.shape[1:] != (3, 3):
        raise ValueError('InterVLA rotation must have shape (T,3,3)')
    if translation.shape != (len(rotation), 3):
        raise ValueError('InterVLA translation must have shape (T,3)')
    if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        raise ValueError('InterVLA object pose contains non-finite values')
    orthogonal = np.matmul(rotation.transpose(0, 2, 1), rotation)
    if not np.allclose(orthogonal, np.eye(3), atol=1e-3):
        raise ValueError('InterVLA object rotation is not rigid')
    if not np.allclose(np.linalg.det(rotation), 1., atol=1e-3):
        raise ValueError('InterVLA object rotation is reflected')
    pose = np.broadcast_to(np.eye(4, dtype=np.float32), (len(rotation), 4, 4)).copy()
    pose[:, :3, :3] = rotation.astype(np.float32)
    pose[:, :3, 3] = translation.astype(np.float32)
    return pose


def object_motion(pose, mesh):
    center = np.asarray(mesh.bounds, dtype=np.float64).mean(0)
    world_center = np.einsum('tij,j->ti', pose[:, :3, :3], center) + pose[:, :3, 3]
    return float(np.linalg.norm(world_center - world_center[0], axis=1).max())


def downsample_30_to_15(values):
    values = np.asarray(values)
    if len(values) < 2:
        raise ValueError('InterVLA sequence is too short to downsample')
    return values[::2].copy()
