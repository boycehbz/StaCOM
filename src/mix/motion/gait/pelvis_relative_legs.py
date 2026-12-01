"""Round9: dense pelvis-relative leg supervision without stance selectors.

The fixed world axes are shared with GT. Only eight leg rotations receive
direct gradients; shape, root, translation and upper body remain observations.
The two anatomical groups are reduced separately, so neither dilutes the other.
"""
import math
import torch
import torch.nn.functional as F

LEG_ROTATIONS = (1, 2, 4, 5, 7, 8, 10, 11)
LEG_POINTS = (4, 5, 7, 8, 10, 11)
FOOT_POINTS = (60, 61, 62, 63, 64, 65)
LOSS_NAMES = ('leg_position', 'leg_velocity')
SETTINGS = dict(leg_foot_position_weight=8., leg_joint_position_weight=8.,
                leg_foot_velocity_weight=.5, leg_joint_velocity_weight=.5,
                leg_position_huber_m=.02, leg_velocity_huber_mps=.25,
                leg_refinement_weight=150., best_leg_position_weight=.4,
                best_leg_velocity_weight=.02)


def init_legs(model, config):
    for name, default in SETTINGS.items():
        value = float(getattr(config, name, default))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(name)
        setattr(model, name, value)
    if getattr(model, 'walk_revised_enabled', False):
        from mix.motion.gait.walk_revised import init_walk
        init_walk(model, config)
        return
    model.locomotion_loss_names += LOSS_NAMES
    model.association_loss_gain = float(getattr(config, 'association_loss_gain', 0.))
    if not math.isfinite(model.association_loss_gain) or model.association_loss_gain < 0:
        raise ValueError('association_loss_gain')
    if model.association_loss_gain:
        from mix.motion.objectives.association_loss import LOSS_NAMES as ASSOCIATION_NAMES
        model.locomotion_loss_names += ASSOCIATION_NAMES


def fixed_shape_motion(model, x):
    start = model.pose_dim
    return torch.cat((x[..., :start], x[..., start:start+10].detach(),
                      x[..., start+10:]), -1)


def leg_native(model, x):
    from utils.body import native_from_motion
    mask = x.new_zeros(x.shape[-1])
    for joint in LEG_ROTATIONS:
        mask[6*joint:6*(joint+1)] = 1
    scoped = x.detach()+(x-x.detach())*mask
    return native_from_motion(model, scoped, vertices=False)[1]


def relative_points(native, data):
    from mix.motion.gait.locomotion import world_points
    world = world_points(native, data)
    return world-world[:, :, :1]


def reduce_frames(value, mask, time):
    # Reduce coordinate/point axes separately from valid frames, keeping the
    # weight independent of point count and excluding both padded pair ends.
    value = value.mean(tuple(range(2, value.ndim)))
    return (value*mask*time[:, None]).sum()/mask.sum().clamp_min(1)


def losses(model, x, data, t, target_native):
    if getattr(model, 'walk_revised_enabled', False):
        from mix.motion.gait.walk_revised import losses as walk_losses
        return walk_losses(model, x, data, t, target_native)
    pred = relative_points(leg_native(model, x), data)
    target = relative_points(target_native.detach(), data).detach()
    frame = data['frame_valid'].to(x)
    pair = frame[:, 1:]*frame[:, :-1]
    time = model.time_weight(t)
    position = x.sum()*0.
    velocity = x.sum()*0.
    for ids, name in ((FOOT_POINTS, 'foot'), (LEG_POINTS, 'joint')):
        p, g = pred[:, :, ids], target[:, :, ids]
        error = F.smooth_l1_loss(p, g, beta=model.leg_position_huber_m,
                                 reduction='none')
        speed = (p[:, 1:]-p[:, :-1])*model.motion_fps
        desired = (g[:, 1:]-g[:, :-1])*model.motion_fps
        speed_error = F.smooth_l1_loss(speed, desired,
            beta=model.leg_velocity_huber_mps, reduction='none')
        position = position+reduce_frames(error, frame, time)*getattr(model, 'leg_'+name+'_position_weight')
        velocity = velocity+reduce_frames(speed_error, pair, time)*getattr(model, 'leg_'+name+'_velocity_weight')
    result = dict(leg_position_loss=position, leg_velocity_loss=velocity)
    if getattr(model, 'association_loss_gain', 0.):
        from mix.motion.objectives.association_loss import extra_losses
        result.update({k: v*model.association_loss_gain for k, v in
                       extra_losses(model, x, data, t, target_native).items()})
    return result


@torch.no_grad()
def metrics(model, native, target_native, data, prefix=''):
    if getattr(model, 'walk_revised_enabled', False):
        from mix.motion.gait.walk_revised import metrics as walk_metrics
        return walk_metrics(model, native, target_native, data, prefix)
    pred, target = relative_points(native, data), relative_points(target_native, data)
    frame = data['frame_valid'].to(pred)
    pair = frame[:, 1:]*frame[:, :-1]
    result = {}
    for ids, name in ((FOOT_POINTS, 'foot'), (LEG_POINTS, 'joint')):
        p, g = pred[:, :, ids], target[:, :, ids]
        distance = (p-g).norm(dim=-1).mean(-1)
        speed = ((p[:, 1:]-p[:, :-1])-(g[:, 1:]-g[:, :-1]))*model.motion_fps
        result[prefix+'leg_'+name+'_position_error_m'] = float((distance*frame).sum()/frame.sum().clamp_min(1))
        result[prefix+'leg_'+name+'_velocity_error_mps'] = float((speed.norm(dim=-1).mean(-1)*pair).sum()/pair.sum().clamp_min(1))
    result[prefix+'leg_supervised_foot_frames'] = float(frame.sum()*2)
    result[prefix+'leg_supervision_coverage'] = 1. if frame.any() else 0.
    return result


def selection_penalty(model, values):
    if getattr(model, 'walk_revised_enabled', False):
        return model.best_walk_weight * values['walk_coordination_score']
    return (model.best_leg_position_weight*(values['leg_foot_position_error_m']+values['leg_joint_position_error_m'])
            +model.best_leg_velocity_weight*(values['leg_foot_velocity_error_mps']+values['leg_joint_velocity_error_mps']))


def preservation_score(native, reference_native, data):
    """All-frame, GT-free final correction prior, with no support selection.

    Preserve the generated leg articulation while collision correction remains
    free to move it when required. This is not zero-velocity foot anchoring.
    """
    pred = relative_points(native, data)
    reference = relative_points(reference_native.detach(), data)
    return sum((pred[:, :, ids]-reference[:, :, ids]).square().mean((-1, -2))
               for ids in (FOOT_POINTS, LEG_POINTS))
