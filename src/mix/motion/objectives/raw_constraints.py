import math

import torch

import torch.nn.functional as F

VERSION = 'double_raw_endpoint_constraints_v22'

WEIGHTS = dict(root_velocity=2., root_acceleration=1., root_plan_velocity=1.,
               contact=4., contact_slip=2., chain_direction=4.,
               bend_plane=2., joint_rotation=4., joint_velocity=1.,
               joint_acceleration=.5, root_foot=2., foot_velocity=1.)

def robust(value):
    return F.smooth_l1_loss(value, torch.zeros_like(value), beta=1., reduction='none')

def reduce_channels(value, mask):
    """Equal actors AND channels, with worst actor/channel and temporal tail.

Channels can be individual hands/feet/joints. Signed errors must be converted
to nonnegative costs first. Empty masks and one-frame windows return zero.
"""
    if value.ndim == 2:
        value = value[..., None]
    if mask.ndim == 2:
        mask = mask[..., None]
    mask = torch.broadcast_to(mask, value.shape).to(value)
    if value.shape[1] == 0:
        return value.sum() * 0
    count = mask.sum(1)
    usable = count > 0
    mean = (value * mask).sum(1) / count.clamp_min(1)
    actor_ok = usable.any(-1)
    actor_mean = (mean * usable).sum(-1) / usable.sum(-1).clamp_min(1)
    average = (actor_mean * actor_ok).sum() / actor_ok.sum().clamp_min(1)
    worst = (mean * usable).amax()
    order = (value * mask).sort(dim=1, descending=True).values
    n = torch.ceil(count * .1).long().clamp_min(1)
    selected = torch.arange(value.shape[1], device=value.device)[None, :, None] < n[:, None]
    tail = (order * selected).sum(1) / n
    tail = (tail * usable).sum() / usable.sum().clamp_min(1)
    return (average + .5 * worst + .25 * tail) / 1.75

def root_dynamics(root, truth, plan, valid):
    pair = valid[:, 1:] * valid[:, :-1]
    triple = pair[:, 1:] * valid[:, :-2]
    delta = torch.diff(root, dim=1)
    target = torch.diff(truth.detach(), dim=1)
    error = delta - target
    # Symmetric teacher targets are avoided: a bad Flow root cannot pull its
    # planner off the recorded path. Existing planner supervision stays live.
    reliability = torch.exp(-((plan.detach() - truth.detach()).norm(dim=-1) / .15).square())
    return dict(
        root_velocity=reduce_channels(robust(error / .02).mean(-1), pair),
        root_acceleration=reduce_channels(robust(torch.diff(error, dim=1) / .02).mean(-1), triple),
        root_plan_velocity=reduce_channels(robust((delta - torch.diff(plan.detach(), dim=1)) / .02).mean(-1),
                                            pair * reliability[:, 1:] * reliability[:, :-1]))

def chain_features(joints):
    chains = ((16, 18, 20), (17, 19, 21), (1, 4, 7), (2, 5, 8))
    a = torch.stack([joints[:, :, b] - joints[:, :, s] for s, b, e in chains], -2)
    b = torch.stack([joints[:, :, e] - joints[:, :, m] for s, m, e in chains], -2)
    a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    # Unnormalised plane normal is continuous at a straight limb; there is no
    # division by a near-zero bend angle or assumed anatomical hinge axis.
    return a, b, torch.cross(a, b, dim=-1)

def contact_input(motion):
    # Reach can change pelvis translation/orientation, spine and the complete
    # arm chain. Shape, legs and auxiliary joint predictions cannot fake reach.
    scope = torch.zeros_like(motion[0, 0])
    for joint in (0, 3, 6, 9, 13, 14, 16, 17, 18, 19, 20, 21):
        scope[6*joint:6*(joint+1)] = 1
    scope[132:312] = 1
    scope[322:325] = 1
    return motion.detach() + (motion - motion.detach()) * scope

def contact_targets(data):
    """Exactly the conditioning target, never simultaneous GT/Pred attraction."""
    out = dict(data)
    for key in ('points', 'normals', 'valid'):
        out['contact_' + key] = data.get('conditioning_contact_' + key, data['contact_' + key])
    return out

def contact_geometry(model, motion, data):
    from utils.hand_geometry import transform_points
    vertices, native = model.sparse_hands(model.smpl, contact_input(motion))
    point = model.sparse_hands.palms(vertices)
    target = data['contact_points'].reshape(*motion.shape[:2], 2, 3).detach()
    normal = data['contact_normals'].reshape_as(target).detach()
    known_normal = normal.norm(dim=-1) > .5
    normal = F.normalize(normal, dim=-1)
    goal = target + model.round8_exterior_gap_m * normal
    distance = (point - target).norm(dim=-1)
    side = ((point - target) * normal).sum(-1)
    active = data['contact_valid'].reshape(*motion.shape[:2], 2).detach() * data['frame_valid'][..., None]
    residual = transform_points(point, data['motion_frame'], data['obj_pose']) - transform_points(goal, data['motion_frame'], data['obj_pose'])
    return dict(point=point, native=native, goal=goal, distance=distance, side=side,
                normal_valid=known_normal, normal=normal, active=active, residual=residual)

def contact_losses(model, motion, data):
    from utils.body import palm_frames
    state = contact_geometry(model, motion, contact_targets(data))
    active = state['active']
    # Same anatomical palm material anchor and exterior margin as round8.
    cost = robust((state['point'] - state['goal']).norm(dim=-1) / .05)
    cost = cost + 2 * robust(F.relu(state['distance'] - model.round8_contact_tolerance_m) / .05)
    cost = cost + 2 * robust(F.relu(model.round8_exterior_gap_m - state['side']) / .02) * state['normal_valid']
    alignment = -(palm_frames(state['native'])[..., 2] * model.palm_normal_sign[None, None, :, None] * state['normal']).sum(-1)
    cost = cost + .1 * F.relu(math.cos(math.radians(model.round8_contact_angle_deg)) - alignment).square() * state['normal_valid']
    if getattr(model, 'contact_balance_v31_enabled', False):
        from mix.motion.pair.contact_balance import hand_weights
        cost = cost * hand_weights(state['distance'], active)
    pair = active[:, 1:] * active[:, :-1]
    slip = robust(torch.diff(state['residual'], dim=1) / .01).mean(-1)
    return dict(contact=reduce_channels(cost, active), contact_slip=reduce_channels(slip, pair))

def native_raw(model, motion):
    from utils.foot_geometry import raw_rotations
    from utils.rotation_conversions import matrix_to_axis_angle
    pose = matrix_to_axis_angle(raw_rotations(motion)).reshape(-1, 156)
    native = model.smpl(motion[..., 312:322].detach().reshape(-1, 10),
                        pose, motion[..., 322:325].reshape(-1, 3), joints_only=True)
    return native.reshape(*motion.shape[:2], -1, 3)

def losses(model, motion, data):
    from utils.foot_geometry import raw_rotations
    from mix.motion.gait.locomotion import world_points
    valid = data['frame_valid'].to(motion)
    pair = valid[:, 1:] * valid[:, :-1]
    triple = pair[:, 1:] * valid[:, :-2]
    native = native_raw(model, motion)
    world = world_points(native, data)
    truth = world_points(data['native_joints'].detach(), data)
    target = model._encode_motion(data).detach()
    rotation, gtrotation = raw_rotations(motion), raw_rotations(target)
    root_rotation = rotation[:, :, :1]
    local = (root_rotation.transpose(-1, -2) @ (native - native[:, :, :1])[..., None]).squeeze(-1)
    gtlocal = (gtrotation[:, :, :1].transpose(-1, -2) @ (data['native_joints'] - data['native_joints'][:, :, :1])[..., None]).squeeze(-1).detach()
    a, b, plane = chain_features(local)
    ga, gb, gplane = chain_features(gtlocal)
    values = root_dynamics(world[:, :, 0], truth[:, :, 0], model.last_motion_plan['position'], valid)
    values.update(contact_losses(model, motion, data))
    values['chain_direction'] = reduce_channels(((a-ga).square().sum(-1)+(b-gb).square().sum(-1))/2, valid)
    values['bend_plane'] = reduce_channels((plane-gplane).square().sum(-1), valid)
    # Individual joints/hands cannot disappear in a body-wide mean. Wrist
    # twist is supervised by SO(3) matrices as well as the limb's bend plane.
    r, g = rotation[:, :, 1:22], gtrotation[:, :, 1:22]
    values['joint_rotation'] = reduce_channels((r-g).square().sum((-1,-2))/8, valid)
    delta = r[:, :-1].transpose(-1,-2) @ r[:, 1:]
    gd = g[:, :-1].transpose(-1,-2) @ g[:, 1:]
    values['joint_velocity'] = reduce_channels(((delta-gd)/.1).square().mean((-1,-2)), pair)
    values['joint_acceleration'] = reduce_channels(robust(torch.diff(delta-gd, dim=1)/.05).mean((-1,-2)), triple)
    feet = world[:, :, [7,8,10,11]]
    gtfeet = truth[:, :, [7,8,10,11]]
    relative = feet - world[:, :, :1]
    gt_relative = gtfeet - truth[:, :, :1]
    values['root_foot'] = reduce_channels(robust((relative-gt_relative)/.05).mean(-1), valid)
    values['foot_velocity'] = reduce_channels(robust(torch.diff(feet-gtfeet, dim=1)/.02).mean(-1), pair)
    weights = dict(WEIGHTS, **getattr(model, 'raw_constraints_v22_weights', {}))
    if set(weights) != set(WEIGHTS):
        raise ValueError('Unknown V22 constraint weight')
    out = {'raw22_'+k+'_loss': v*weights[k] for k,v in values.items() if k != 'contact'}
    # Replace legacy GT-only arm-scoped contact, not add a conflicting target.
    out['v10_contact_loss'] = values['contact'] * weights['contact']
    if getattr(model, 'root_workspace_v34_enabled', False):
        from mix.motion.pair.root_workspace import loss as root_workspace_loss
        out['root_workspace_v34_loss'] = root_workspace_loss(model, motion, data)
    return out

def rollout(model, data, steps=20, gradient_steps=3):
    from mix.motion.pair.training import aligned_training_data
    data=aligned_training_data(data)
    from mix.motion.pair.forward_contact import body_losses
    from mix.motion.objectives.posture_constraints import losses as posture_losses
    if not 1 <= gradient_steps <= steps:
        raise ValueError('Require 1 <= gradient_steps <= sampling steps')
    b, t = data['frame_valid'].shape
    x = torch.randn(b, t, model.input_feats, device=data['frame_valid'].device)
    with torch.no_grad():
        for i in range(steps-gradient_steps):
            x = x - model._predict_velocity(x, data, x.new_full((b,), 1-i/steps))/steps
    for i in range(steps-gradient_steps, steps):
        x = x - model._predict_velocity(x, data, x.new_full((b,), 1-i/steps))/steps
    motion = model._decode_motion(x, frame_valid=data['frame_valid'])
    raw = model.last_raw_foot_motion
    result = body_losses(model, motion, raw, data, model._encode_motion(data).detach())
    result.update(posture_losses(model, motion, raw, data))
    return result, motion
