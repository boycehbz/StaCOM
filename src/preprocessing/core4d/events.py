"""Round10 event targets with explicit handling of invalid overlapping GT events."""
import numpy as np
import torch
from mix.motion.gait.event_book import teacher_book
from mix.motion.gait.event_book_cache import KEYS
from mix.motion.gait.locomotion import world_points
from mix.motion.gait.trajectory_step_plan import yaw_axes, local_xz
from utils.rotation_conversions import axis_angle_to_matrix


def build_target(data):
    batch = {k: torch.as_tensor(v)[None] for k, v in data.items()}
    world = world_points(batch['native_joints'], batch)
    rotation = batch['motion_frame'][..., :3, :3] @ axis_angle_to_matrix(batch['pose'][:, :, 0, :3])
    sole, valid = batch['gt_sole_height'], batch['frame_valid']
    raw = teacher_book(world, sole, rotation, valid)
    n = int(valid.sum())
    entries, repaired = [], False
    for k in range(int(raw['count'][0])):
        a, peak, z = (int(raw[key][0, k]) for key in ('start', 'peak', 'end'))
        side = int((raw['first'][0]+k) % 2)
        if not 0 <= a < peak < z <= n:
            repaired = True
            continue
        entries.append(dict(start=a, peak=peak, end=z, side=side, height=float(raw['height'][0, k])))
    entries.sort(key=lambda e: e['peak'])
    separated = []
    for event in entries:
        if separated and event['peak']-separated[-1]['peak'] < 6:
            repaired = True
            if event['height'] > separated[-1]['height']:
                separated[-1] = event
        else:
            separated.append(event)
    merged = []
    for event in separated:
        if merged and merged[-1]['side'] == event['side']:
            repaired = True
            old = merged[-1]
            old['end'] = max(old['end'], event['end'])
            if event['height'] > old['height']:
                old['peak'], old['height'] = event['peak'], event['height']
        else:
            merged.append(dict(event))
    for previous, current in zip(merged, merged[1:]):
        if previous['end'] >= current['start']:
            repaired = True
            cut = (previous['peak']+current['peak'])//2
            previous['end'] = cut
            current['start'] = cut+1
    # Existing valid target books keep their exact values. Invalid events are
    # excluded, never turned into reversed intervals or fabricated foot lifts.
    kept = [e for e in merged if e['start'] < e['peak'] < e['end']]
    if len(kept) != len(merged):
        raise ValueError('Cannot construct a coherent alternating event target')
    target = {k: raw[k].clone().zero_() for k in KEYS}
    target['count'][0] = len(kept)
    target['first'][0] = kept[0]['side'] if kept else 0
    target['travel'] = raw['travel']
    feet = world[:, :, [60, 61, 62, 63, 64, 65]].reshape(1, world.shape[1], 2, 3, 3).mean(-2)
    axes = yaw_axes(rotation)
    for k, e in enumerate(kept):
        a, z, side = e['start'], min(n-1, e['end']), e['side']
        for key in ('start', 'peak', 'end'):
            target[key][0, k] = e[key]
        target['censored'][0, k] = target['censored'].new_tensor([a == 0, e['end'] >= n])
        target['height'][0, k] = sole[0, a:z+1, side].clamp_min(0).max()
        offset = local_xz(feet[0, z, side]-feet[0, z, 1-side], axes[0, a])
        sign = 1 if side == 0 else -1
        target['landing'][0, k] = torch.stack((sign*(sign*offset[0]).clamp_min(.12), offset[1]))
    return {k: target[k][0].numpy() for k in KEYS}, repaired
