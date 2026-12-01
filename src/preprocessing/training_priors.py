"""Fit the MIX priors from training records in the current checkout."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from mix.cache_identity import cache_source_digest
from mix.paths import training_cache
from mix.motion.checkpoint_io import atomic_save
from mix.motion.data import CORE, CORE_DATA
from mix.motion.data_sources import SINGLE_CACHE
from mix.motion.gait.locomotion import world_points
from mix.motion.pair.natural_arm import build as build_core_arm
from mix.motion.priors import build_arm_union
from mix.motion.task_transfer import BANK, FPS, LENGTH, body_features, stage, task_features
from utils.io import sha256, write_json

def build_bank(cache, path=BANK):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    cache = Path(cache)
    manifest = json.loads((cache/'manifest.json').read_text())
    identity = dict(version='conditional_omomo_training_clips', training_windows=manifest['identity'], rows=len(manifest['rows']['train']),
                    code_sha256=cache_source_digest(Path(__file__)), clip_frames=LENGTH, physical_fps=FPS,
                    split='train', uses_calibration_or_test=False)
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved['identity'] != identity:
            raise ValueError('Conditional clip cache identity changed')
        return saved
    features, conditions, records = [], [], []
    rejected = Counter(); seen = set()
    torch.set_num_threads(2)
    for index, row in enumerate(manifest['rows']['train']):
        assert row['split'] == 'train'
        with np.load(cache/row['file']) as z:
            data = {k: torch.from_numpy(np.array(z[k]))[None] for k in
                    ('native_joints', 'motion_frame', 'obj_pose', 'ground_height',
                     'frame_valid', 'contact_points', 'contact_valid', 'gt_sole_height')}
        n = int(data['frame_valid'].sum())
        if n < LENGTH:
            rejected['short'] += 1; continue
        world = world_points(data['native_joints'], data)
        feature, leg = body_features(world, data)
        condition = task_features(data, world, leg)
        for start in range(0, n-LENGTH+1, 12):
            source_start = row['source_start']+2*start
            key = (row['source_id'], source_start)
            if key in seen:
                continue
            seen.add(key)
            f, c = feature[0, start:start+LENGTH], condition[0, start:start+LENGTH]
            sole = data['gt_sole_height'][0, start:start+LENGTH]
            valid = (torch.isfinite(f).all() and torch.isfinite(c).all()
                     and sole.min() > -.04 and f[:, 0].min() > .25 and f[:, 0].max() < 1.5
                     and f[:, 1:3].max() < 2.7 and torch.diff(f[:, 1:7], dim=0).abs().max() < .45
                     and torch.diff(world[0, start:start+LENGTH, 0], dim=0).norm(dim=-1).max() < .20)
            if not valid:
                rejected['geometry_or_jump'] += 1; continue
            features.append(f); conditions.append(c)
            records.append(dict(source_id=row['source_id'], file=row['file'], start=start,
                                source_frame=source_start, stage=stage(c)))
        if index % 1000 == 0:
            print('BANK', index, len(features), flush=True)
    saved = dict(identity=identity, features=torch.stack(features), conditions=torch.stack(conditions),
                 records=records, rejected=dict(rejected),
                 stage_counts=dict(Counter(r['stage'] for r in records)))
    atomic_save(saved, path)
    write_json(path.with_suffix('.json'), dict(identity=identity, sha256=sha256(path),
               clips=len(features), stage_counts=saved['stage_counts'], rejected=dict(rejected),
               quality_note='Geometry/continuity screening only; not a human naturalness certification.'))
    print('BANK_DONE', len(features), saved['stage_counts'], flush=True)
    return saved

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--omomo-cache', type=Path, required=True)
    args = parser.parse_args()
    # Earlier local installations already have the sealed full-data priors.
    # Match both the source windows and both priors before reusing them.
    archived = {
        SINGLE_CACHE/'manifest.json': '7a22bfb5170e599bde6b4ea4b5e2c9201f46ee1ba26c4a3b61395cdadfaa9031',
        CORE/'train.json': '9c643c5376c07905751c6a700ae1607bf90df4f21b0217d3e86902ac3bc38e73',
        training_cache('motion')/'priors/arm_union/prior.npz': '99bf4467bf6cbfcf3041cb77693bfa6b5de5ac51fb7fea43f1a3d7a7c44a2622',
        BANK: '895236cbfe051f4a6c8e4ba61d5a51af94400f795d4817c9bedb9ec838399ba7',
    }
    if all(p.is_file() and sha256(p) == digest for p,digest in archived.items()):
        print('Reusing verified full-data training priors')
        raise SystemExit(0)
    build_core_arm(CORE_DATA)
    build_arm_union()
    build_bank(args.omomo_cache)
