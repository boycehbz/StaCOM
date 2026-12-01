"""Build paired windows, train-only statistics and object geometry from repaired annotations."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import joblib
import numpy as np
import torch
import trimesh

from mix.paths import DATA_FOLDER
from utils.io import ROOT, sha256, write_json, atomic_npz, now
from preprocessing.core4d.events import build_target
from model.amp_features import features as amp_features, FEATURE_DIM
from utils.distance import geometry_cache
from utils.rotation_conversions import axis_angle_to_matrix, matrix_to_rotation_6d
from mix.touch.conditioning import build_fixed_condition


def paired_window(arrays, start, end, length=120, repair=False):
    """[T,P,...] -> [P,120,...], with a shared fixed horizontal origin."""
    real = end-start
    origin = arrays['obj_pose'][start, :3, 3].copy()
    origin[1] = 0
    frame = np.eye(4, dtype=np.float32)
    frame[:3, 3] = origin
    mask = np.zeros((2, length), np.float32)
    mask[:, :real] = 1
    floor = float(arrays.get('estimated_ground_y_m', 0.)) if repair else 0.
    result = dict(frame_valid=mask,
        motion_frame=np.broadcast_to(frame, (2, length, 4, 4)).copy(),
        ground_height=np.full(2, floor, np.float32))
    keys = ('pose', 'betas', 'trans', 'native_joints', 'joints', 'gt_sole_height',
            'contact_points', 'contact_normals', 'contact_valid')
    if repair:
        keys += ('root_pelvis_world', 'arm_chain_length_m', 'leg_chain_length_m')
    for key in keys:
        value = np.array(arrays[key][start:end], dtype=np.float32, copy=True)
        if key == 'gt_sole_height':
            value -= floor
        if key in ('trans', 'native_joints', 'joints', 'contact_points'):
            value -= origin
        value = np.moveaxis(value, 1, 0)
        if real < length:
            value = np.concatenate((value, np.repeat(value[:, -1:], length-real, axis=1)), axis=1)
        if key in ('pose', 'betas', 'trans', 'contact_points', 'contact_normals', 'contact_valid'):
            value = value[:, :, None]
        result[key] = value
    result['contact_valid'] *= mask[:, :, None, None]
    for key in ('contact_points', 'contact_normals'):
        result[key] *= result['contact_valid'][..., None]
    trajectory = arrays['obj_pose'][start:end].astype(np.float32)
    trajectory = np.concatenate((trajectory, np.repeat(trajectory[-1:], length-real, axis=0)))
    result['obj_pose'] = np.broadcast_to(trajectory, (2, length, 4, 4)).copy()
    for key in ('hand_label_valid', 'wrist_label_valid'):
        result[key] = np.broadcast_to(mask[..., None], (2, length, 2)).copy()
    # Official hand rotations are supervised, but no unsupported grasp label is invented.
    result['grasp_valid'] = np.zeros((2, length, 2), np.float32)
    result['hold_valid'] = result['contact_valid'][:, :, 0].copy()
    local = arrays['contact_points'][start:end]
    rot = arrays['obj_pose'][start:end, :3, :3]
    local = np.einsum('tji,tphj->tphi', rot,
        local-arrays['obj_pose'][start:end, None, None, :3, 3])
    if real > 1:
        result['hold_valid'][:, 1:real] *= np.moveaxis(np.linalg.norm(np.diff(local, axis=0), axis=-1) < .015, 1, 0)
    result['gt_palm_surface_error_m'] = np.moveaxis(arrays['contact_distances'][start:end], 1, 0)
    if real < length:
        result['gt_palm_surface_error_m'] = np.pad(result['gt_palm_surface_error_m'], ((0, 0), (0, length-real), (0, 0)), mode='edge')
    for p in range(2):
        event, repaired = build_target({k: v[p] for k, v in result.items()})
        result.setdefault('event_target_repaired', np.zeros(2, bool))[p] = repaired
        for key, value in event.items():
            result.setdefault('event_target_' + key, np.empty((2, *value.shape), value.dtype))[p] = value
    result['event_cache_hit'] = np.ones(2, bool)
    return result


def prepare(data_root=DATA_FOLDER/'smplx/core4d/contacts_10cm', cache=DATA_FOLDER/'motion/core4d/supervision', repair=True):
    torch.set_num_threads(2)
    cache = Path(cache)
    data_root = Path(data_root)
    source_manifest = data_root / 'conversion_manifest.json'
    identity = dict(data_manifest_sha256=sha256(source_manifest),
                    preparation_sha256=sha256(Path(__file__)),
                    events_sha256=sha256(Path(__file__).with_name('events.py')),
                    representation='paired_world_horizontal_origin_v1')
    if repair:
        from preprocessing.core4d.ground_reference import estimate_ground
        identity.update(repair_version='metric_root_sparse_v2',
            ground_reference_sha256=sha256(Path(__file__).with_name('ground_reference.py')))
    identity_path = cache / 'identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Motion cache identity changed')
    write_json(identity_path, identity)
    if (cache / 'manifest.json').exists():
        old = json.loads((cache / 'manifest.json').read_text())
        if old['status'] == 'complete':
            print('MOTION_CACHE_ALREADY_COMPLETE', flush=True)
            return
    data_meta = json.loads(source_manifest.read_text())
    geometry, mesh_features, objects = {}, {}, {}
    for relative, record in data_meta['meshes'].items():
        mesh_path = data_root / relative
        if sha256(mesh_path) != record['sha256']:
            raise ValueError('Mesh changed: ' + relative)
        key = record['sha256'][:24]
        objects[relative] = key
        destination = cache / 'geometry' / (key + '.npz')
        mesh = trimesh.load(mesh_path, force='mesh', process=False)
        if not destination.exists():
            print('GEOMETRY ' + relative, flush=True)
            base = geometry_cache(mesh, cache / 'geometry/normalized64', 64)
            fine = geometry_cache(mesh, cache / 'geometry/normalized128', 128)
            values = dict(base)
            values.update({'training_body_' + k: v for k, v in fine.items()})
            atomic_npz(destination, **{k: v.numpy() for k, v in values.items()})
        # Seeded sampling and BPS are exactly the existing double touch inputs.
        state = np.random.get_state()
        try:
            mesh_features[relative] = build_fixed_condition(mesh, np.eye(4, dtype=np.float32)[None], seed=42)
        finally:
            np.random.set_state(state)
    totals = np.zeros(523, np.float64)
    squares = totals.copy()
    amp_sum, amp_square = np.zeros(FEATURE_DIM, np.float64), np.zeros(FEATURE_DIM, np.float64)
    count = 0
    prior = []
    windows, ground_records = {}, {}
    for split in ('train', 'calibration', 'evaluation'):
        annotations = joblib.load(data_root / f'annot/{split}.pkl')
        rows = []
        previous, arrays = None, None
        for i, sequence in enumerate(annotations):
            meta = sequence['meta']
            if meta['source_id'] != previous:
                with np.load(data_root / 'sequences' / (meta['source_id'] + '.npz')) as z:
                    arrays = {k: z[k].copy() for k in z.files}
                if repair:
                    ground = estimate_ground(arrays)
                    arrays['estimated_ground_y_m'] = ground['height_m']
                    ground_records[meta['source_id']] = ground
                previous = meta['source_id']
            path = cache / 'windows' / split / f'{i:05d}.npz'
            if path.exists():
                with np.load(path) as z:
                    sample = {k: z[k].copy() for k in z.files}
            else:
                sample = paired_window(arrays, meta['source_start'], meta['source_end'], repair=repair)
                geo = mesh_features[meta['obj_path']]
                obj = sample['obj_pose'][0]
                points = geo['obj_points'][0]
                world = np.concatenate((np.einsum('tij,nj->tni', obj[:, :3, :3], points[:, :3])+obj[:, None, :3, 3],
                                         np.einsum('tij,nj->tni', obj[:, :3, :3], points[:, 3:])), -1).astype(np.float32)
                sample['obj_points'] = np.broadcast_to(world, (2, *world.shape)).copy()
                sample['obj_bps'] = np.broadcast_to(geo['obj_bps'][0], (2, 120, 1024)).copy()
                atomic_npz(path, **sample)
            rows.append(dict(file=str(path.relative_to(cache)), object_key=objects[meta['obj_path']],
                mesh=str((data_root/meta['obj_path']).resolve()), source_id=meta['source_id'],
                source_start=meta['source_start'], source_end=meta['source_end']))
            if split == 'train':
                pose = torch.from_numpy(sample['pose'][:, :, 0]).reshape(2, 120, 52, 3)
                rotation = axis_angle_to_matrix(pose)
                six = matrix_to_rotation_6d(rotation).flatten(-2).numpy()
                encoded = np.concatenate((six, sample['betas'][:, :, 0], sample['trans'][:, :, 0],
                                          sample['joints'].reshape(2, 120, 198)), -1)
                valid = sample['frame_valid'] > .5
                x = encoded[valid].astype(np.float64)
                totals += x.sum(0)
                squares += (x*x).sum(0)
                count += len(x)
                tensor = {k: torch.from_numpy(v) for k, v in sample.items()}
                features = amp_features(rotation, tensor['native_joints'], tensor, fps=30.).numpy()[valid].astype(np.float64)
                amp_sum += features.sum(0)
                amp_square += (features*features).sum(0)
                prior.append(rotation[:, ::4, 1:13].numpy()[valid[:, ::4]].reshape(-1, 12, 9))
            if i % 50 == 0 or i+1 == len(annotations):
                print(json.dumps(dict(event='motion_cache', split=split, windows=i+1, total=len(annotations))), flush=True)
        windows[split] = rows
    assets = cache / 'assets'
    assets.mkdir(parents=True, exist_ok=True)
    mean = totals/count
    std = np.sqrt(np.maximum(squares/count-mean*mean, 0)).clip(.01)
    np.save(assets/'mean_523.npy', mean.astype(np.float32))
    np.save(assets/'std_523.npy', std.astype(np.float32))
    amp_mean = amp_sum/count
    amp_std = np.sqrt(np.maximum(amp_square/count-amp_mean*amp_mean, 0)).clip(.01)
    atomic_npz(assets/'amp_statistics.npz', mean=amp_mean.astype(np.float32), std=amp_std.astype(np.float32))
    poses = np.concatenate(prior).astype(np.float64)
    center = poses-poses.mean(0)
    covariance = np.einsum('nji,njk->jik', center, center)/len(poses)+np.eye(9)[None]*.0025
    precision = np.linalg.inv(covariance)
    distances = np.einsum('nji,jik,njk->nj', center, precision, center)
    atomic_npz(assets/'posture_prior.npz', joints=np.arange(1, 13), mean=poses.mean(0).astype(np.float32),
        precision=precision.astype(np.float32), threshold=np.maximum(np.quantile(distances, .999, axis=0), 25.).astype(np.float32))
    write_json(cache/'manifest.json', dict(status='complete', **identity, windows=windows, created_at=now(),
        data_root=str(data_root.resolve()), ground_reference=ground_records,
        statistics_split='train', statistics_person_frames=count, hand_source=data_meta['hand_pose_policy'],
        geometry_resolutions=dict(hands=64, body=128), body_model_sha256=data_meta['body_model_sha256'],
        assets_sha256={p.name: sha256(p) for p in sorted(assets.glob('*')) if p.is_file()}))
    print('MOTION_CACHE_COMPLETE', flush=True)
