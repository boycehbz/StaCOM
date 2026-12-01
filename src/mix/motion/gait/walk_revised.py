import torch

import torch.nn.functional as F

from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS, leg_native

from mix.motion.gait.locomotion import world_points

from utils.rotation_conversions import matrix_to_rotation_6d

LOSS_NAMES = ('walk_distribution_position', 'walk_distribution_rotation',
              'walk_distribution_velocity', 'walk_distribution_bilateral',
              'walk_coordination')

HALPE_LEGS = (11, 12, 13, 14, 15, 16, 20, 21, 22, 23, 24, 25)

POINTS = (4, 5, 7, 8, 10, 11, 60, 61, 62, 63, 64, 65)

LEFT = (4, 7, 10, 60, 61, 62)

RIGHT = (5, 8, 11, 63, 64, 65)

def init_walk(model, config):
    model.association_loss_gain = float(config.association_loss_gain)
    model.walk_coordination_weight = float(config.walk_coordination_weight)
    model.walk_window = int(config.walk_window)
    model.best_walk_weight = float(config.best_walk_weight)
    assert model.association_loss_gain == 4. and model.walk_window >= 24
    assert model.walk_coordination_weight > 0
    model.joint_gait_enabled = bool(getattr(config, 'joint_gait_enabled', False))
    if model.joint_gait_enabled:
        from mix.motion.gait.joint_gait import init
        init(model, config)
    else:
        model.locomotion_loss_names += LOSS_NAMES

def phase_mask(x):
    """523D reconstruction/flow mask: exclude leg rotations and leg HALPE xyz."""
    mask = x.new_ones(x.shape[-1])
    for j in LEG_ROTATIONS:
        mask[6*j:6*(j+1)] = 0
    for j in HALPE_LEGS:
        mask[325+3*j:325+3*(j+1)] = 0
    return mask

def upper_body_mean(error, data, order=0):
    mask = torch.ones_like(error)
    mask[..., [j-1 for j in LEG_ROTATIONS]] = 0
    if 'wrist_label_valid' in data:
        wrist = data['wrist_label_valid']
        if order >= 1:
            wrist = wrist[:, 1:]*wrist[:, :-1]
        if order >= 2:
            wrist = wrist[:, 1:]*wrist[:, :-1]
        mask[..., -2:] = wrist
    return (error*mask).sum(-1)/mask.sum(-1).clamp_min(1)

def body_points(native, data):
    world = world_points(native, data)
    # Pelvis left/right hips give the detached horizontal body frame.
    lateral = world[:, :, 2]-world[:, :, 1]
    lateral = lateral.detach().clone(); lateral[..., 1] = 0
    lateral = F.normalize(lateral, dim=-1, eps=1e-6)
    up = torch.zeros_like(lateral); up[..., 1] = 1
    forward = torch.cross(lateral, up, dim=-1)
    basis = torch.stack((lateral, up, forward), -1)
    return torch.einsum('btji,btnj->btni', basis, world-world[:, :, :1])

def distribution_error(pred, target, valid, scale):
    """Per-sequence quantiles: changing which frame attains a pose is free.

    Invalid frames never enter sorting, and invalid derivative endpoints are
    excluded by the caller. Fixed quantiles also avoid max-only outlier wins.
    """
    values = []
    q = pred.new_tensor((.05, .25, .5, .75, .95))
    for b in range(len(pred)):
        mask = valid[b] > .5
        if not mask.any():
            values.append(pred[b].sum()*0)
            continue
        p = torch.quantile(pred[b, mask], q, dim=0)
        g = torch.quantile(target[b, mask].detach(), q, dim=0)
        values.append(.5*((p-g)/scale).square().mean())
    return torch.stack(values)

def coordination(world, target_world, frame, fps=30., length=48):
    """One composite requirement, independent of the GT foot phase.

    Moving windows need bilateral excursion, repeated lead exchanges and lift
    on BOTH feet. Root travel is observed/detached. Stationary windows have zero
    demand. No speed-to-zero target and no GT support labels are used.
    """
    length = min(length, world.shape[1])
    zero = world.sum()*0
    if length < 4:
        return zero.expand(len(world)), {}
    stride = max(1, length//2)
    def windows(v):
        return v.unfold(1, length, stride).movedim(-1, 2)
    valid = windows(frame).amin(-1)
    target_root = windows(target_world[:, :, 0].detach())
    current_root = windows(world[:, :, 0].detach())
    target_delta = torch.diff(target_root, dim=2)[..., [0, 2]]
    current_delta = torch.diff(current_root, dim=2)[..., [0, 2]]
    travel = torch.maximum(target_delta.norm(dim=-1).sum(-1), current_delta.norm(dim=-1).sum(-1))
    duration = (length-1)/fps
    speed = travel/duration
    # Observe actual movement, with a GT-root floor against slowing-down escapes.
    # Neither root contributes gradients; GT feet never choose the step phase.
    active = ((travel-.05)/.15).clamp(0, 1)*valid
    target_direction = target_root[:, :, -1]-target_root[:, :, 0]
    direction = current_root[:, :, -1]-current_root[:, :, 0]
    direction = torch.where(direction[..., [0,2]].norm(dim=-1,keepdim=True)>.02, direction, target_direction)
    direction[..., 1] = 0
    direction = F.normalize(direction.detach(), dim=-1, eps=1e-6)
    feet = world[:, :, 60:66].reshape(*world.shape[:2], 2, 3, 3)
    ankle = windows(world[:, :, [7, 8]]-world[:, :, :1])
    projected = (ankle*direction[:, :, None, None]).sum(-1)
    q = world.new_tensor((.1, .9))
    extent = torch.quantile(projected, q, dim=2)
    span = extent[1]-extent[0]
    desired_span = (.06+.28*speed).clamp(.06, .35).detach()
    excursion = (F.relu(desired_span[..., None]-span)/.1).square().mean(-1)
    lead = projected[..., 0]-projected[..., 1]
    extremes = torch.quantile(lead, q, dim=2)
    desired_lead = desired_span*.5
    both_lead = ((F.relu(desired_lead-extremes[1])/.1).square()
                 +(F.relu(desired_lead+extremes[0])/.1).square())*.5
    centered = projected-projected.mean(2, keepdim=True)
    amplitude = centered.square().mean(2).clamp_min(.0001).sqrt()
    correlation = (centered[..., 0]*centered[..., 1]).mean(2)/(amplitude[..., 0]*amplitude[..., 1])
    opposite = F.relu(correlation+.15).square()
    # Soft lead exchanges are counted only after substantial leg separation.
    ownership = torch.tanh(lead/(desired_lead[..., None].clamp_min(.03)))
    changes = torch.diff(ownership, dim=2).abs().sum(-1)/2
    needed = (travel/.55).clamp(max=duration*2.5).detach()
    exchanges = F.relu(needed-changes).square()
    # Whole-foot clearance relative to the lower foot, not a fixed heel anchor.
    floor_relative = feet[..., 1].amin(-1)
    clearance = floor_relative-floor_relative.amin(-1, keepdim=True)
    heights = windows(clearance)
    high = torch.quantile(heights, .9, dim=2)
    desired_height = (.015+.025*speed).clamp(.015, .05).detach()
    lift = (F.relu(desired_height[..., None]-high)/.03).square().mean(-1)
    terms = dict(excursion=excursion, bilateral_lead=both_lead, opposite=opposite,
                 exchanges=exchanges, lift=lift)
    cost = sum(terms.values())/len(terms)
    count = active.sum(-1).clamp_min(1)
    result = (cost*active).sum(-1)/count
    details = {k: (v*active).sum()/active.sum().clamp_min(1) for k, v in terms.items()}
    details.update(active_windows=active.sum(), soft_exchanges=(changes*active).sum()/active.sum().clamp_min(1),
                   required_exchanges=(needed*active).sum()/active.sum().clamp_min(1))
    return result, details

def losses(model, x, data, t, target_native):
    if getattr(model, 'joint_gait_enabled', False):
        from mix.motion.gait.joint_gait import losses as joint_losses
        return joint_losses(model, x, data, t, target_native)
    native = leg_native(model, x)
    p = body_points(native, data)
    g = body_points(target_native.detach(), data).detach()
    frame = data['frame_valid'].to(x)
    pair = frame[:, 1:]*frame[:, :-1]
    time = model.time_weight(t)
    rotation = model.rotations(x)[:, :, LEG_ROTATIONS]
    target_rotation = model.rotations(model._encode_motion(data).detach())[:, :, LEG_ROTATIONS].detach()
    pos = distribution_error(p[:, :, POINTS], g[:, :, POINTS], frame, .05)
    angle = distribution_error(matrix_to_rotation_6d(rotation), matrix_to_rotation_6d(target_rotation), frame, .25)
    vel = distribution_error(torch.diff(p[:, :, POINTS], dim=1)*model.motion_fps,
                             torch.diff(g[:, :, POINTS], dim=1)*model.motion_fps, pair, .5)
    da = rotation[:, :-1].transpose(-1, -2)@rotation[:, 1:]
    dg = target_rotation[:, :-1].transpose(-1, -2)@target_rotation[:, 1:]
    angular = distribution_error((da-torch.eye(3, device=x.device))*model.motion_fps,
                                 (dg-torch.eye(3, device=x.device))*model.motion_fps, pair, 2.)
    bilateral = distribution_error(p[:, :, LEFT]-p[:, :, RIGHT], g[:, :, LEFT]-g[:, :, RIGHT], frame, .05)
    gain = model.association_loss_gain*.25
    result = {k+'_loss': (v*time).mean()*gain for k, v in
              zip(LOSS_NAMES[:4], (pos, angle, .5*(vel+angular), bilateral))}
    coord, _ = coordination(world_points(native, data), world_points(target_native.detach(), data),
                             frame, model.motion_fps, model.walk_window)
    result['walk_coordination_loss'] = (coord*time).mean()*model.walk_coordination_weight
    return result

@torch.no_grad()
def metrics(model, native, target_native, data, prefix=''):
    if getattr(model, 'joint_gait_enabled', False):
        from mix.motion.gait.joint_gait import metrics as joint_metrics
        return joint_metrics(model, native, target_native, data, prefix)
    p, g = world_points(native, data), world_points(target_native, data)
    score, detail = coordination(p, g, data['frame_valid'], model.motion_fps, model.walk_window)
    return {prefix+'walk_coordination_score': float(score.mean()),
            **{prefix+'walk_'+k: float(v) for k, v in detail.items()}}
