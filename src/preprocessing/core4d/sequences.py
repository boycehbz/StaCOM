import numpy as np

from utils.storage import ROOT, DATA_ROOT, SLOTS, fresh_directory, sha256, validate_trajectory, write_json

def sequence_split(name, seed=42):
    import hashlib
    value = int(hashlib.sha256(f'{seed}:{name}'.encode()).hexdigest()[:8], 16) % 100
    return 'train' if value < 80 else 'calibration' if value < 90 else 'evaluation'

def rigidify_trajectory(values, policy='project'):
    """Nearest SO(3) rotation; log the distortion instead of treating R.T as inverse."""
    pose = np.array(values, dtype=np.float64, copy=True)
    if pose.ndim != 3 or pose.shape[1:] != (4, 4) or not np.isfinite(pose).all():
        raise ValueError('Invalid source object trajectory')
    if not np.allclose(pose[:, 3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError('Invalid source homogeneous transform row')
    rotation = pose[:, :3, :3]
    u, singular, vh = np.linalg.svd(rotation)
    if (np.linalg.det(rotation) <= 0).any() or singular.min() < 1e-6:
        raise ValueError('Singular or reflected source object matrix cannot be safely repaired')
    error = np.max(np.abs(rotation.transpose(0, 2, 1) @ rotation - np.eye(3)), axis=(1, 2))
    if policy == 'strict' and (error > 1e-3).any():
        raise ValueError('Nonrigid source rotation under strict policy')
    projected = u @ vh
    report = dict(frames_over_1e_3=int((error > 1e-3).sum()),
                  max_orthogonality_error=float(error.max()),
                  minimum_singular_value=float(singular.min()),
                  max_projection_frobenius=float(np.linalg.norm(projected - rotation, axis=(1, 2)).max()))
    pose[:, :3, :3] = projected
    return validate_trajectory(pose), report
