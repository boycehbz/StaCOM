import math

import torch

import torch.nn.functional as F

from mix.motion.gait.locomotion import world_points

WEIGHTS = dict(swing_clearance=4., swing_trajectory=4., swing_velocity=.25,
               foot_landing=4.)

SETTINGS = dict(swing_refinement_weight=150., swing_release_height_m=.005,
                swing_release_speed_mps=.08, swing_airborne_height_m=.06,
                best_swing_weight=.2)

LEG_JOINTS = (1, 2, 4, 5, 7, 8, 10, 11)

def init_swing(model, config):
    model.swing_enabled = bool(getattr(config, 'swing_enabled', False))
    if getattr(model, 'round9_enabled', False):
        from mix.motion.gait.pelvis_relative_legs import init_legs
        init_legs(model, config)
        return
    for key, default in {**{k+'_weight': v for k, v in WEIGHTS.items()}, **SETTINGS}.items():
        value = float(getattr(config, key, default))
        if not math.isfinite(value) or value < 0:
            raise ValueError(key)
        setattr(model, key, value)
    if model.swing_enabled:
        if not model.round6_revised_enabled or not model.locomotion_enabled:
            raise ValueError('Swing supervision requires revised fixed-world locomotion')
        model.locomotion_loss_names += tuple(WEIGHTS)

def foot_geometry(native):
    points = native[:, :, 60:66].reshape(*native.shape[:2], 2, 3, 3)
    return points.mean(-2), points[..., 1].amin(-1)

@torch.no_grad()
def targets(model, target_native, data):
    if '_swing_targets' in data:
        return data['_swing_targets']
    from mix.motion.objectives.posture import support_targets
    truth = world_points(target_native.detach(), data)
    frame = data['frame_valid'] > .5
    support, _ = support_targets(truth[:, :, 60:66], frame, model.motion_fps,
                                model.support_height_m, model.support_speed_mps,
                                data.get('ground_height', model.ground_height))
    # A toe/heel pivot is still support; do not label a rolling foot airborne.
    stance = support.reshape(*frame.shape, 2, 3).bool().any(-1)
    feet, height = foot_geometry(truth)
    pair = frame[:, 1:] & frame[:, :-1]
    valid = torch.zeros_like(frame)
    valid[:, 1:] |= pair
    valid[:, :-1] |= pair
    # "Not support" also includes uncertain labels or a whole body floating
    # above a mismatched floor. Require the other GT foot to support the body
    # and actual relative clearance before supervising a swing. Do not teach
    # two hovering feet as a pair of simultaneous steps.
    relative_height = height-height.amin(-1, keepdim=True)
    swing = ~stance & valid[..., None] & stance.flip(-1) & (relative_height > .005)
    landing = torch.zeros_like(stance)
    landing[:, 1:] = swing[:, :-1] & stance[:, 1:] & pair[..., None]
    onset = landing.clone()
    for offset in (1, 2):
        # Continue only through contiguous stance, never across padding or a
        # new swing. Three landing frames cover the initial load transfer.
        extension = onset[:, :-offset]
        for j in range(1, offset+1):
            extension = extension & stance[:, j:stance.shape[1]-offset+j] & valid[:, j:valid.shape[1]-offset+j, None]
        landing[:, offset:] |= extension
    value = dict(swing=swing, stance=stance, landing=landing, pair=pair,
                 height=height, relative=feet-truth[:, :, 0, None], feet=feet)
    data['_swing_targets'] = value
    return value

def scoped_native(model, x):
    from utils.body import native_from_motion
    mask = x.new_zeros(x.shape[-1])
    for joint in LEG_JOINTS:
        mask[6*joint:6*(joint+1)] = 1
    scoped = x.detach() + (x-x.detach())*mask
    return native_from_motion(model, scoped, vertices=False)[1]

def values(model, native, data, target):
    pred = world_points(native, data)
    feet, height = foot_geometry(pred)
    relative = feet-pred[:, :, 0, None]
    delta = relative-target['relative']
    velocity = (relative[:, 1:]-relative[:, :-1])*model.motion_fps
    desired = (target['relative'][:, 1:]-target['relative'][:, :-1])*model.motion_fps
    huber = lambda a, b, beta: F.smooth_l1_loss(a, b, beta=beta, reduction='none')
    return dict(
        swing_clearance=huber(height, target['height'], .02),
        swing_trajectory=huber(relative, target['relative'], .02).mean(-1),
        swing_velocity=huber(velocity, desired, .25).mean(-1),
        foot_landing=huber(delta[..., [0, 2]], torch.zeros_like(delta[..., [0, 2]]), .02).mean(-1)
                     + huber(height, target['height'], .02),
        height_error=(height-target['height']).abs(),
        trajectory_error=delta.norm(dim=-1),
        landing_error=delta[..., [0, 2]].norm(dim=-1)+(height-target['height']).abs())

def losses(model, x, data, t, target_native):
    if getattr(model, 'round9_enabled', False):
        from mix.motion.gait.pelvis_relative_legs import losses as dense_losses
        return dense_losses(model, x, data, t, target_native)
    if not getattr(model, 'swing_enabled', False):
        return {}
    target = targets(model, target_native, data)
    leg_native=scoped_native(model,x)
    result = values(model, leg_native, data, target)
    masks = dict(swing_clearance=target['swing'], swing_trajectory=target['swing'],
                 swing_velocity=(target['swing'][:, 1:] | target['swing'][:, :-1]) & target['pair'][..., None],
                 foot_landing=target['landing'])
    weight = model.time_weight(t)[:, None, None]
    terms={key+'_loss': (result[key]*mask*weight).sum()/mask.sum().clamp_min(1)
            *getattr(model, key+'_weight') for key, mask in masks.items()}
    if getattr(model,'round8_enabled',False):
        from mix.motion.gait.contact_step_dynamics import step_losses
        terms.update(step_losses(model,leg_native,target_native,data,t))
    return terms

@torch.no_grad()
def inferred_swing(model, sole, frame):
    """Release airborne/lifting feet without treating horizontal skating as swing.

    Use relative sole clearance: common root bobbing is not a lift. Toe rolls
    keep a low sole and remain eligible for support. No GT enters this rule.
    """
    height = sole-sole.amin(-1, keepdim=True)
    speed = torch.zeros_like(height)
    pair = (frame[:, 1:] > .5) & (frame[:, :-1] > .5)
    if frame.shape[1] > 1:
        speed[:, 1:] = (height[:, 1:]-height[:, :-1])*model.motion_fps*pair[..., None]
        speed[:, 0] = speed[:, 1]
    airborne = torch.zeros_like(height, dtype=torch.bool)
    for index in range(frame.shape[1]):
        moving = (height[:, index] > model.swing_release_height_m) & (speed[:, index].abs() > model.swing_release_speed_mps)
        high = height[:, index] > model.swing_airborne_height_m
        keep = torch.zeros_like(high) if index == 0 else airborne[:, index-1] & pair[:, index-1, None] & (height[:, index] > model.swing_release_height_m)
        airborne[:, index] = (moving | high | keep) & (frame[:, index, None] > .5)
    return airborne

def refinement_loss(native, reference_native, data, swing):
    """Preserve generated swing softly; no GT, hard veto or output rollback."""
    pred = world_points(native, data)
    reference = world_points(reference_native.detach(), data)
    feet, height = foot_geometry(pred)
    ref_feet, ref_height = foot_geometry(reference)
    relative = feet-pred[:, :, 0, None]
    ref_relative = ref_feet-reference[:, :, 0, None]
    height = height-height.amin(-1, keepdim=True)
    ref_height = ref_height-ref_height.amin(-1, keepdim=True)
    error = (relative-ref_relative).square().mean(-1)+torch.relu(ref_height-height-.005).square()
    return (error*swing).sum(-1)/swing.sum(-1).clamp_min(1)
