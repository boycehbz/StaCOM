import argparse
import hashlib
import io

import json

from pathlib import Path

import numpy as np

import torch

from torch import nn

from mix.cache_identity import cache_source_digest
from mix.paths import DATA_FOLDER
from utils.io import sha256, write_json

VERSION = 'double_train_arm_mixture_v18'

JOINTS = ((13, 16, 18, 20), (14, 17, 19, 21))

DEFAULT = DATA_FOLDER / 'motion/core4d/arm_prior'

TRAIN_WEIGHTS = dict(arm_prior=8., arm_chain=25., arm_velocity=.05)

def build(data, directory=DEFAULT):
    """Equal maximum samples per training sequence; never use held-out poses."""
    from scipy.spatial.transform import Rotation
    from sklearn.cluster import MiniBatchKMeans
    data, directory = Path(data), Path(directory)
    manifest = json.loads((data/'conversion_manifest.json').read_text())
    identity = dict(version=VERSION, source_manifest_sha256=sha256(data/'conversion_manifest.json'),
        code_sha256=cache_source_digest(Path(__file__)), split='train', joints=JOINTS,
        clusters=16, samples_per_sequence=192, correction_horizon_frames=6,
        envelope_quantile=.995, correction_quantile=.99, seed=42)
    identity = json.loads(json.dumps(identity))
    path = directory/'prior.npz'
    if path.exists():
        # The released prepared dataset ships this verified prior without its build manifest.
        if (not (directory/'manifest.json').exists()
                and identity['source_manifest_sha256'] == 'ea5b132069fc1dfd22d1d095ac15cf79fdae6afa689b257b2f7c873c1f19833f'
                and sha256(path) == '969733fba593ee3c1c180e9765111fda6dfa12b777f6cdc96b180e04cfaa73f8'):
            return path
        saved = json.loads((directory/'manifest.json').read_text())
        if saved['identity'] != identity or saved['sha256'] != sha256(path):
            raise ValueError('Arm prior identity changed; use a new cache directory')
        return path
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError('Partial arm prior cache; inspect before rebuilding')
    directory.mkdir(parents=True, exist_ok=True)
    samples, changes, sources = [[], []], [[], []], []
    for row in manifest['records']:
        if row['split'] != 'train':
            continue
        source = data/'sequences'/(row['source_id']+'.npz')
        if sha256(source) != row['sequence_cache_sha256']:
            raise ValueError('Training sequence identity mismatch: '+str(source))
        with np.load(source, allow_pickle=False) as z:
            pose = z['pose'].reshape(-1, 2, 52, 3)
        indices = np.unique(np.linspace(0, len(pose)-1, min(192, len(pose))).astype(int))
        for side, joints in enumerate(JOINTS):
            rotations = Rotation.from_rotvec(pose[:, :, joints].reshape(-1, 3)).as_matrix()
            rotations = rotations.reshape(len(pose), 2, 4, 3, 3)
            samples[side].append(rotations[indices].reshape(-1, 36))
            if len(pose) > 6:
                ids = indices[indices < len(pose)-6]
                relative = rotations[ids].swapaxes(-1, -2) @ rotations[ids+6]
                angles = np.linalg.norm(Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec(), axis=-1)
                changes[side].append(angles.reshape(-1, 4))
        sources.append(dict(source_id=row['source_id'], sha256=row['sequence_cache_sha256']))
    centers, precision, thresholds, budgets, counts = [], [], [], [], []
    for side in range(2):
        x = np.concatenate(samples[side])
        km = MiniBatchKMeans(n_clusters=16, random_state=42, batch_size=2048,
                            n_init=3, max_iter=100).fit(x)
        labels = km.predict(x)
        means, precisions, cutoffs = [], [], []
        counts.append(np.bincount(labels, minlength=16).tolist())
        for cluster in range(16):
            subset = x[labels == cluster]
            if len(subset) < 40:
                raise ValueError('Insufficient training support for arm cluster')
            mean = subset.mean(0)
            covariance = np.cov(subset, rowvar=False)
            ridge = max(float(np.trace(covariance)/36)*.05, 1e-4)
            inverse = np.linalg.inv(covariance + np.eye(36)*ridge)
            residual = subset-mean
            distance = np.einsum('ni,ij,nj->n', residual, inverse, residual)
            means.append(mean); precisions.append(inverse)
            cutoffs.append(max(float(np.quantile(distance, .995)), 1.))
        centers.append(means); precision.append(precisions); thresholds.append(cutoffs)
        # A local correction is bounded by observed six-frame changes. This
        # preserves generated motion; these are not clinical joint limits.
        budgets.append(np.maximum(np.quantile(np.concatenate(changes[side]), .99, axis=0), .01))
    temporary = directory/'prior.tmp.npz'
    np.savez_compressed(temporary, centers=np.asarray(centers, np.float32),
        precision=np.asarray(precision, np.float32), thresholds=np.asarray(thresholds, np.float32),
        correction_radians=np.asarray(budgets, np.float32), joints=np.asarray(JOINTS))
    temporary.replace(path)
    write_json(directory/'manifest.json', dict(identity=identity, sha256=sha256(path),
        training_sources=sources, cluster_counts=counts,
        correction_budget_deg=np.rad2deg(budgets).tolist(),
        interpretation='Empirical coupled arm envelope and six-frame change budget, not clinical anatomy'))
    return path

class ArmPrior(nn.Module):
    def __init__(self, path, expected_sha256, embedded=None):
        super().__init__()
        content = Path(path).read_bytes() if embedded is None else embedded
        if hashlib.sha256(content).hexdigest() != expected_sha256:
            raise ValueError('Natural arm prior hash mismatch')
        with np.load(io.BytesIO(content), allow_pickle=False) as z:
            if not np.array_equal(z['joints'], JOINTS):
                raise ValueError('Unexpected natural arm joint order')
            for name in ('centers', 'precision', 'thresholds', 'correction_radians'):
                value = torch.from_numpy(z[name].copy())
                if not torch.isfinite(value).all():
                    raise ValueError('Nonfinite arm statistics')
                self.register_buffer(name, value, persistent=False)
        if (self.thresholds <= 0).any() or (self.correction_radians <= 0).any():
            raise ValueError('Invalid natural arm statistics')

    def score(self, rotations):
        features = torch.stack([rotations[:, :, list(j)].flatten(-3) for j in JOINTS], 2)
        delta = features[..., None, :] - self.centers
        distances = torch.einsum('btask,askl,btasl->btas', delta, self.precision, delta)
        # Shape: batch(actor), time, left/right. Different natural arm modes
        # remain separate instead of averaging them into a single pose.
        return (distances/self.thresholds).amin(-1).clamp_min(0)

    def correction_limits(self, ids):
        result = self.correction_radians.new_zeros(len(ids))
        for side, joints in enumerate(JOINTS):
            for j, joint in enumerate(joints):
                if joint in ids:
                    result[ids.index(joint)] = self.correction_radians[side, j]
        return result

def install(model, config):
    model.natural_arm_v18_enabled = bool(getattr(config, 'natural_arm_v18_enabled', False))
    if model.natural_arm_v18_enabled:
        model.natural_arm_prior = ArmPrior(config.natural_arm_prior_path, config.natural_arm_prior_sha256,
                                           getattr(config, 'embedded_arm_prior', None))
        model.natural_arm_prior.to(next(model.parameters()).device)
        model.natural_arm_v18_weights = dict(config.natural_arm_v18_weights)

def reduce_arms(value, valid):
    """Preserve the worst hand and actor, instead of hiding it in body means."""
    from mix.motion.objectives.feasibility import balanced
    return balanced(.5*(value.mean(-1)+value.amax(-1)), valid)

def training_losses(model, motion, target, valid):
    from utils.foot_geometry import raw_rotations
    from model.amp_features import angular_velocity
    rot, truth = raw_rotations(motion), raw_rotations(target.detach())
    score = model.natural_arm_prior.score(rot)
    chain = []
    velocities = []
    for joints in JOINTS:
        # Relative to the torso: collar -> shoulder -> elbow -> wrist. These
        # compositions teach coordination without moving root/legs to cheat.
        a = rot[:, :, joints[0]]; b = truth[:, :, joints[0]]
        terms = []
        for joint in joints[1:]:
            a = a @ rot[:, :, joint]; b = b @ truth[:, :, joint]
            terms.append((a-b).square().sum((-1, -2))/8)
        terms = torch.stack(terms, -1)
        chain.append(.5*(terms.mean(-1)+terms.amax(-1)))
        dv = angular_velocity(rot[:, :, list(joints)], model.motion_fps)
        gv = angular_velocity(truth[:, :, list(joints)], model.motion_fps)
        error = torch.nn.functional.smooth_l1_loss(dv-gv, torch.zeros_like(dv), beta=.5, reduction='none')
        velocities.append(error[:, 1:].mean((-1, -2)))
    values = dict(arm_prior=reduce_arms(torch.relu(score-1).square(), valid),
        arm_chain=reduce_arms(torch.stack(chain, -1), valid),
        arm_velocity=reduce_arms(torch.stack(velocities, -1), valid[:, 1:]*valid[:, :-1]))
    if set(model.natural_arm_v18_weights) != set(TRAIN_WEIGHTS):
        raise ValueError('Incomplete natural arm training losses')
    return {'posture_'+k+'_loss':v*model.natural_arm_v18_weights[k] for k,v in values.items()}

def bounded_correction(curve, gate, weights, limits):
    """Bound the SO(3) increment's norm, not each coordinate independently."""
    raw = torch.tanh(curve)*weights[None, None, :, None]
    norm = raw.norm(dim=-1, keepdim=True)
    bounded = raw * (limits[None, None, :, None]/norm.clamp_min(1e-8)).clamp(max=1.)
    return bounded*gate[..., None]

def admission(score, reference_score, valid, tolerance=1e-4):
    # Already atypical generated poses may only stay equal or improve. Never
    # reject the unchanged reference just because the model learned it badly.
    allowed = reference_score.detach().clamp_min(1.)
    excess = torch.relu(score-allowed)*valid[..., None]
    return bool((excess <= tolerance).all()), excess

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DATA_FOLDER/'smplx/core4d/contacts_10cm')
    p.add_argument('--output', type=Path, default=DEFAULT)
    a = p.parse_args()
    print(build(a.data, a.output))
