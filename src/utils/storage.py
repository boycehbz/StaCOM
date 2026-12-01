import errno
import hashlib
import os
import shutil

import json

from pathlib import Path

import numpy as np
from mix.paths import ROOT

DATA_ROOT = ROOT / 'data/smplx/core4d/core4d_smplx_120_native_v3'

SLOTS = ['person0_left', 'person0_right', 'person1_left', 'person1_right']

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
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)

def snapshot(source, target):
    """Atomically retain a checkpoint whose writer replaces the source at each save."""
    if target.exists() and source.samefile(target):
        return
    temporary = target.with_suffix('.link.tmp')
    temporary.unlink(missing_ok=True)
    try:
        os.link(source, temporary)
    except OSError as error:
        if error.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP, errno.EMLINK):
            raise
        shutil.copyfile(source, temporary)
    os.replace(temporary, target)


def periodic_snapshot(source, completed_epochs):
    if completed_epochs > 0 and completed_epochs % 5 == 0:
        snapshot(source, source.parent/f'epoch_{completed_epochs:03d}.pkl')


def fresh_directory(path):
    """Never overwrite an earlier run, a symlink, or single-person assets."""
    path = Path(path).absolute()
    protected = [ROOT / 'contact_model_fixed', ROOT / 'touchModel_fixed',
                 ROOT / 'data/CORE4D_real', ROOT / 'new_model']
    resolved = path.resolve()
    if path.is_symlink() or any(resolved == p or p in resolved.parents for p in protected):
        raise ValueError(f'Protected output path: {path}')
    legacy = ROOT / 'data/smplx'
    if legacy == resolved or (legacy in resolved.parents and legacy / 'core4d' not in resolved.parents):
        raise ValueError(f'SMPL-X outputs must be inside {legacy / "core4d"}')
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty directory: {path}')
    path.mkdir(parents=True, exist_ok=True)
    return path

def validate_trajectory(trajectory):
    pose = np.asarray(trajectory, dtype=np.float32)
    if pose.ndim != 3 or pose.shape[1:] != (4, 4) or not len(pose) or not np.isfinite(pose).all():
        raise ValueError('Expected finite nonempty object trajectory (T,4,4)')
    rotation = pose[:, :3, :3]
    if (not np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), atol=1e-3)
            or not np.allclose(np.linalg.det(rotation), 1, atol=1e-3)
            or not np.allclose(pose[:, 3], [0, 0, 0, 1], atol=1e-5)):
        raise ValueError('Object poses must be rigid world=R@local+t transforms')
    return pose
