from collections import defaultdict

import json

from pathlib import Path

import numpy as np

from mix.paths import training_cache
from utils.io import sha256, write_json

from mix.motion.pair.natural_arm import JOINTS, DEFAULT

def build_arm_union(directory=None):
    from scipy.spatial.transform import Rotation
    from sklearn.cluster import MiniBatchKMeans
    from mix.motion.data_sources import ensure_omomo_index
    directory = Path(directory or training_cache('motion')/'priors/arm_union')
    index = ensure_omomo_index()
    core = DEFAULT/'prior.npz'
    identity = dict(version='mix_train_arm_modes_union_v1', core_sha256=sha256(core),
        omomo_identity=index['identity'], samples_per_recording=192, clusters_omomo=16,
        quantile=.995, seed=42, fps=15., source='official_train_minus_group_calibration')
    path, manifest = directory/'prior.npz', directory/'manifest.json'
    if path.exists():
        previous = json.loads(manifest.read_text())
        if previous['identity'] != identity or previous['sha256'] != sha256(path):
            raise ValueError('Mixed arm prior identity changed')
        return path
    directory.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for row in index['rows']:
        if row['split'] == 'train':
            groups[row['source_id']].append(row)
    samples, changes = [[], []], [[], []]
    source_hashes = {}
    for number, (source, rows) in enumerate(sorted(groups.items())):
        rows.sort(key=lambda row: row['source_start'])
        lengths = np.array([(r['frames']+1)//2 for r in rows])
        cumulative = np.concatenate(([0], np.cumsum(lengths)))
        selected = np.unique(np.linspace(0, cumulative[-1]-1, min(192, cumulative[-1])).astype(int))
        for row_number, row in enumerate(rows):
            ids = selected[(selected >= cumulative[row_number]) & (selected < cumulative[row_number+1])]-cumulative[row_number]
            if not len(ids):
                continue
            with np.load(row['window_file']) as z:
                pose = z['pose'][:int(z['frame_valid'].sum()):2].reshape(-1, 52, 3)
            ids = ids[ids < len(pose)]
            for side, joints in enumerate(JOINTS):
                r = Rotation.from_rotvec(pose[:, joints].reshape(-1, 3)).as_matrix().reshape(len(pose), 4, 3, 3)
                samples[side].append(r[ids].reshape(-1, 36))
                temporal = ids[ids+6 < len(pose)]
                if len(temporal):
                    relative = r[temporal].swapaxes(-1, -2)@r[temporal+6]
                    changes[side].append(np.linalg.norm(Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec(), axis=-1).reshape(-1, 4))
            source_hashes[row['window_file']] = sha256(Path(row['window_file']))
        if number % 100 == 0:
            print('MIX_ARM_PRIOR', number, len(groups), flush=True)
    centers, precisions, thresholds, budgets, counts = [], [], [], [], []
    for side in range(2):
        x = np.concatenate(samples[side])
        clustering = MiniBatchKMeans(n_clusters=16, random_state=42, batch_size=2048,
            n_init=3, max_iter=100).fit(x)
        labels = clustering.predict(x)
        means, matrices, cutoffs = [], [], []
        counts.append(np.bincount(labels, minlength=16).tolist())
        for cluster in range(16):
            subset = x[labels == cluster]
            if len(subset) < 40:
                raise ValueError('Insufficient OMOMO arm cluster support')
            mean = subset.mean(0)
            covariance = np.cov(subset, rowvar=False)
            ridge = max(float(np.trace(covariance)/36)*.05, 1e-4)
            inverse = np.linalg.inv(covariance+np.eye(36)*ridge)
            delta = subset-mean
            distance = np.einsum('ni,ij,nj->n', delta, inverse, delta)
            means.append(mean)
            matrices.append(inverse)
            cutoffs.append(max(float(np.quantile(distance, .995)), 1.))
        centers.append(means)
        precisions.append(matrices)
        thresholds.append(cutoffs)
        budgets.append(np.maximum(np.quantile(np.concatenate(changes[side]), .99, axis=0), .01))
    with np.load(core) as z:
        result = {name: z[name].copy() for name in z.files}
    for name, new in (('centers', centers), ('precision', precisions), ('thresholds', thresholds)):
        result[name] = np.concatenate((result[name], np.asarray(new, np.float32)), axis=1)
    result['correction_radians'] = np.maximum(result['correction_radians'], np.asarray(budgets, np.float32))
    temporary = directory/'prior.tmp.npz'
    np.savez_compressed(temporary, **result)
    temporary.replace(path)
    write_json(manifest, dict(identity=identity, sha256=sha256(path), omomo_cluster_counts=counts,
        train_recordings=sorted(groups), source_window_sha256=source_hashes,
        core_modes_retained=16, omomo_modes_added=16,
        policy='minimum distance over separate empirical modes; original Core thresholds unchanged'))
    return path
