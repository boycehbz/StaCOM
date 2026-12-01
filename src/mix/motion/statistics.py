"""Cache train-only full-body AMP statistics from both real datasets."""
import hashlib
import json
from pathlib import Path
import torch
import numpy as np
from utils.io import write_json, sha256
from mix.motion.device import to_device
from model.amp_features import real_features


def teacher_data(cache, index):
    """Read only teacher arrays: no SDF grids, BPS or object surface transfer."""
    from torch.utils.data._utils.collate import default_collate
    fields = ('pose', 'betas', 'trans', 'joints', 'native_joints',
              'frame_valid', 'motion_frame', 'obj_pose', 'ground_height')
    pairs, row = cache['pairs'], cache['rows'][index]
    if pairs.kind == 'core':
        people = pairs.core_body_pair(index, fields)
    else:
        with np.load(pairs.directory/row['file'], allow_pickle=False) as z:
            people = [{k: torch.from_numpy(z[k].copy()) for k in fields}]
    result = default_collate(people)
    return {k: value.cuda() for k, value in result.items()}


def statistics(model, core, omomo, directory, identity):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    path, manifest = directory/(key+'.pt'), directory/(key+'.json')
    if path.exists() and manifest.exists():
        receipt = json.loads(manifest.read_text())
        if receipt['identity'] != identity or receipt['sha256'] != sha256(path):
            raise ValueError('MIX AMP statistics identity mismatch')
        return torch.load(path, map_location='cpu', weights_only=False)
    moments, motion_moments = [], []
    counts = {}
    with torch.no_grad():
        for dataset, cache in (('core4d', core), ('omomo', omomo)):
            count = 0
            total = square = None
            motion_total = motion_square = None
            for i in range(len(cache['pairs'])):
                data = teacher_data(cache, i)
                features = real_features(model, data)[data['frame_valid'] > .5].double()
                motion = model._encode_motion(data)[data['frame_valid'] > .5].double()
                if not torch.isfinite(features).all():
                    raise ValueError('Nonfinite AMP teacher features')
                total = features.sum(0) if total is None else total+features.sum(0)
                square = features.square().sum(0) if square is None else square+features.square().sum(0)
                motion_total = motion.sum(0) if motion_total is None else motion_total+motion.sum(0)
                motion_square = motion.square().sum(0) if motion_square is None else motion_square+motion.square().sum(0)
                count += len(features)
                if i % 100 == 0:
                    print('MIX_AMP_STATISTICS', dataset, i, len(cache['pairs']), flush=True)
            counts[dataset] = count
            moments.append((total/count, square/count))
            motion_moments.append((motion_total/count, motion_square/count))
    count = sum(counts.values())
    # Each dataset contributes half the updates, independent of corpus size.
    mean = torch.stack([x[0] for x in moments]).mean(0)
    second = torch.stack([x[1] for x in moments]).mean(0)
    std = (second-mean.square()).clamp_min(0).sqrt().clamp_min(.05)
    motion_mean = torch.stack([x[0] for x in motion_moments]).mean(0)
    motion_second = torch.stack([x[1] for x in motion_moments]).mean(0)
    motion_std = (motion_second-motion_mean.square()).clamp_min(0).sqrt().clamp_min(1e-4)
    result = dict(mean=mean.float().cpu(), std=std.float().cpu(), count=count,
        motion_mean=motion_mean.float().cpu(), motion_std=motion_std.float().cpu(),
        dataset_frames=counts, identity=identity)
    temporary = path.with_suffix('.tmp.pt')
    torch.save(result, temporary)
    temporary.replace(path)
    write_json(manifest, dict(identity=identity, sha256=sha256(path), dataset_frames=counts))
    return result


def install_motion_statistics(model, cfg, stats, directory):
    directory = Path(directory)
    key = hashlib.sha256(json.dumps(stats['identity'], sort_keys=True).encode()).hexdigest()[:16]
    mean_path, std_path = directory/(key+'_motion_mean.npy'), directory/(key+'_motion_std.npy')
    np.save(mean_path, stats['motion_mean'].numpy())
    np.save(std_path, stats['motion_std'].numpy())
    with torch.no_grad():
        model.global_mean.copy_(stats['motion_mean'].to(model.global_mean))
        model.global_std.copy_(stats['motion_std'].to(model.global_std))
    cfg.motion_mean_path, cfg.motion_std_path = str(mean_path), str(std_path)
    cfg.mix_normalization = 'equal_dataset_moments_on_train_only_actual_actors'
