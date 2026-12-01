"""Per-actor coupled objectives; all geometry uses metres and world Y up."""
import math
import torch
import torch.nn.functional as F
from mix.motion.pair.coordination import root_reach, arm_lengths
from mix.motion.objectives.repair_losses import huber, boundary_mask
from mix.motion.pair.support import support_values
from mix.motion.gait.locomotion import world_points
from utils.rotation_conversions import matrix_to_axis_angle

IDS = [0, 3, 6, 9, 12, 15, 16, 17, 18, 19, 1, 2, 4, 5, 7, 8]
RADII = [.12, .13, .14, .14, .10, .10, .08, .08, .06, .06, .09, .09, .08, .08, .06, .06]


def per_actor(value, mask):
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    mask = torch.broadcast_to(mask, value.shape).to(value)
    den = mask.flatten(1).sum(-1)
    avg = (value*mask).flatten(1).sum(-1)/den.clamp_min(1)
    return avg, den > 0


def balanced(value, mask, worst=.5, tail=.25):
    """Equal actor means, worse partner, and each actor's upper error tail."""
    avg, usable = per_actor(value, mask)
    mean = (avg*usable).sum()/usable.sum().clamp_min(1)
    pair = avg.reshape(-1, 2).amax(-1)
    pair_ok = usable.reshape(-1, 2).any(-1)
    hard = (pair*pair_ok).sum()/pair_ok.sum().clamp_min(1)
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    mask = torch.broadcast_to(mask, value.shape)
    frame_den = mask.flatten(2).sum(-1) if value.ndim > 2 else mask
    frame_value = ((value*mask).flatten(2).sum(-1)/frame_den.clamp_min(1)
                   if value.ndim > 2 else value*mask)
    order = torch.sort(frame_value, dim=1, descending=True).values
    count = torch.ceil((frame_den > 0).sum(1)*.1).long().clamp_min(1)
    select = torch.arange(order.shape[1], device=order.device)[None] < count[:, None]
    top = (order*select).sum(1)/count
    tail_value = (top*usable).sum()/usable.sum().clamp_min(1)
    return (mean+worst*hard+tail*tail_value)/(1+worst+tail)


def pair_depth(native, truth=None):
    a, b = native[0::2, :, IDS], native[1::2, :, IDS]
    distance = torch.cdist(a, b)
    radii = native.new_tensor(RADII)
    minimum = radii[:, None]+radii[None, :]
    if truth is not None:
        desired = torch.cdist(truth[0::2, :, IDS], truth[1::2, :, IDS])
        minimum = torch.minimum(minimum, (desired-.01).clamp_min(0))
    depth = F.relu(minimum-distance)
    cost = (depth/.03).square().amax((-1, -2))+.25*(depth/.03).square().mean((-1, -2))
    return cost.repeat_interleave(2, 0), depth.amax((-1, -2)).repeat_interleave(2, 0)


def foot_tilt(native):
    points = native[:, :, 60:66].reshape(*native.shape[:2], 2, 3, 3)
    normal = torch.cross(points[..., 0, :]-points[..., 2, :], points[..., 1, :]-points[..., 2, :], dim=-1)
    normal = F.normalize(normal, dim=-1, eps=1e-7)
    sine = (1-normal[..., 1].square()).clamp_min(0)
    return sine, torch.rad2deg(torch.acos(normal[..., 1].abs().clamp(0, 1)))


def leg_limit(rotation, limits):
    local = matrix_to_axis_angle(rotation[:, :, [1, 2, 4, 5]])
    angle = local.norm(dim=-1, keepdim=True)
    local = torch.where(angle > math.pi, local*(1-2*math.pi/angle.clamp_min(1e-8)), local)
    lower = local.new_tensor(limits['lower_rad'])
    upper = local.new_tensor(limits['upper_rad'])
    excess = F.relu(lower-local)+F.relu(local-upper)
    return (excess/math.radians(10)).square().mean((-1, -2))


def contact_window(active, valid, radius=8):
    return F.max_pool1d(active.amax(-1)[:, None], 2*radius+1, stride=1, padding=radius)[:, 0]*valid


def losses(model, motion, native, data):
    world = world_points(native, data)
    truth = world_points(data['native_joints'].detach(), data)
    valid = data['frame_valid'].to(world)
    plan = model.last_motion_plan
    gait = model.last_gait_plan
    contact = world_points(data.get('conditioning_contact_points', data['contact_points']).squeeze(2), data).detach()
    active = data.get('conditioning_contact_valid', data['contact_valid']).squeeze(2).detach()*valid[..., None]
    confidence = .1+.9*data['contact_valid'].squeeze(2).detach()
    root, gt_root = world[:, :, 0], truth[:, :, 0]
    edge = boundary_mask(valid)
    root_error = huber((root-gt_root)/.10, 1.).mean(-1)
    plan_error = huber((plan['position']-gt_root)/.10, 1.).mean(-1)
    support = support_values(world, plan['position'], plan['rotation'], gait['book_table'], valid)
    support_plan = support_values(world, plan['position'], plan['rotation'], gait['book_table'], valid, root=plan['position'])
    out = dict(root=balanced(root_error, valid)+.5*balanced(root_error, edge),
               plan=balanced(plan_error, valid)+.5*balanced(plan_error, edge),
               reach=balanced(huber(root_reach(world, contact)/.05, 1.)*confidence, active),
               plan_reach=balanced(huber(root_reach(world, contact, plan['position'])/.05, 1.)*confidence, active),
               support=balanced(huber(support['excess']/.05, 1.), support['support_mask'])
                       +balanced(huber(support_plan['excess']/.05, 1.), support_plan['support_mask']),
               landing=balanced(huber(support['landing_error']/.05, 1.).mean(-1), support['landing_mask']))
    reliability = .25+.75*torch.exp(-((plan['position'].detach()-gt_root).norm(dim=-1)/.15).square())
    out['agreement'] = balanced(huber((root-plan['position'].detach())/.10, 1.).mean(-1)*reliability, valid)
    pair_cost, _ = pair_depth(world, truth)
    out['pair_collision'] = balanced(pair_cost, valid)
    rot = model.rotations(motion)
    gtrot = model.rotations(model._encode_motion(data)).detach()
    frame = data['motion_frame'][..., :3, :3]
    orientation, target_orientation = frame@rot[:, :, 0], frame@gtrot[:, :, 0]
    rel = orientation[0::2].transpose(-1, -2)@orientation[1::2]
    rel_gt = target_orientation[0::2].transpose(-1, -2)@target_orientation[1::2]
    out['pair_heading'] = balanced(((rel-rel_gt).square().sum((-1, -2))/8).repeat_interleave(2, 0), valid)
    # Local object coordinates teach actor-specific position/direction, not a fixed radius.
    obj = data['obj_pose']
    a = (obj[..., :3, :3].transpose(-1, -2)@(root-obj[..., :3, 3])[..., None]).squeeze(-1)
    g = (obj[..., :3, :3].transpose(-1, -2)@(gt_root-obj[..., :3, 3])[..., None]).squeeze(-1)
    window = contact_window(active, valid)
    band = F.relu((a[..., [0, 2]]-g[..., [0, 2]]).norm(dim=-1)-.10)
    out['workspace'] = balanced(huber(band/.10, 1.), window)
    out['object_heading'] = balanced((orientation-target_orientation).square().sum((-1, -2))/8, window)
    teacher = data.get('_gt_plan_teacher', getattr(model, 'last_plan_gt_teacher', None))
    teacher_rot = model.rotations(teacher['teacher_motion'].detach()).detach()
    reliable = teacher['geometric_reliability_mask'].detach()
    side = torch.tensor([0, 1, 0, 1], device=world.device)
    target_leg = torch.where(reliable[:, :, side, None, None] > .5,
                             teacher_rot[:, :, [1, 2, 4, 5]], gtrot[:, :, [1, 2, 4, 5]])
    out['leg_local'] = balanced((rot[:, :, [1, 2, 4, 5]]-target_leg).square().sum((-1, -2))/8, valid)
    out['leg_limit'] = balanced(leg_limit(rot, model.double_v5_limits), valid)
    sine, _ = foot_tilt(world)
    gt_sine, _ = foot_tilt(truth)
    stance = (gait['state'].detach().argmax(-1) == 0)*valid[..., None]
    # Permit real heel/toe pivots; penalize rolling almost onto the side of a foot.
    limit = math.sin(math.radians(model.double_v5_settings['stance_tilt_deg']))**2
    out['stance_orientation'] = balanced(F.relu(sine-torch.maximum(gt_sine.detach(), sine.new_tensor(limit))).square(), stance)
    # Continuous relative-body dynamics include boundary and phase transitions.
    pair = valid[:, 1:]*valid[:, :-1]
    triple = pair[:, 1:]*valid[:, :-2]
    relative = world[:, :, 1:22]-world[:, :, :1]
    teacher_world = world_points(model._decode_smpl(teacher['teacher_motion'].detach(), return_native=True)[2].detach(), data)
    reference = teacher_world[:, :, 1:22]-teacher_world[:, :, :1]
    accel = torch.diff(relative-reference, n=2, dim=1)*model.motion_fps**2
    out['dynamics'] = balanced(huber(accel/5., 1.).mean((-1, -2)), triple)
    # Training count head gets its direct demand losses through the existing event book.
    return {'v5_'+k+'_loss': v*model.double_v5_weights[k] for k, v in out.items()}


def solver_terms(model, candidate, native, data):
    valid = data['frame_valid']
    world = world_points(native, data)
    rotation = model.rotations(candidate)
    sine, tilt = foot_tilt(world)
    stance = (model.last_gait_plan['state'].detach().argmax(-1) == 0).to(valid)*valid[..., None]
    limit = math.sin(math.radians(model.double_v5_settings['stance_tilt_deg']))**2
    foot = (F.relu(sine-limit).square()*stance).sum(-1)/stance.sum(-1).clamp_min(1)
    collision, depth = pair_depth(world)
    leg = leg_limit(rotation, model.double_v5_limits)
    support = support_values(world, model.last_motion_plan['position'], model.last_motion_plan['rotation'],
                             model.last_gait_plan['book_table'], valid)
    s = (huber(support['excess']/.05, 1.)*support['support_mask']).sum(-1)/support['support_mask'].sum(-1).clamp_min(1)
    settings = model.double_v5_settings
    return settings['solver_foot_weight']*foot+settings['solver_pair_weight']*collision+settings['solver_leg_weight']*leg+settings['solver_support_weight']*s, dict(
        v5_pair_depth=depth, v5_foot_tilt=(tilt*stance).amax(-1), v5_leg_limit=leg)
