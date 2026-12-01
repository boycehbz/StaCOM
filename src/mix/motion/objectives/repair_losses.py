import torch

import torch.nn.functional as F

from mix.motion.gait.locomotion import world_points

from mix.motion.gait.strict_step_plan import sample

from mix.motion.gait.trajectory_step_plan import yaw_axes

from utils.rotation_conversions import matrix_to_axis_angle

def mean(value, mask):
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    mask = torch.broadcast_to(mask, value.shape)
    return (value*mask).sum()/mask.sum().clamp_min(1.)

def huber(error, beta):
    return F.smooth_l1_loss(error, torch.zeros_like(error), beta=beta, reduction='none')

def boundary_mask(valid, width=15):
    return (((valid.cumsum(1) <= width) | (valid.flip(1).cumsum(1).flip(1) <= width)) * valid).to(valid)

def arm_budget(truth, gt_contacts):
    # Shoulder-elbow-wrist-palm chain, not a pelvis-centred arm sphere.
    shoulder = truth[:, :, [16, 17]]
    lengths = ((shoulder-truth[:, :, [18, 19]]).norm(dim=-1)
        +(truth[:, :, [18, 19]]-truth[:, :, [20, 21]]).norm(dim=-1)
        +(truth[:, :, [20, 21]]-truth[:, :, [28, 43]]).norm(dim=-1))
    # Existing geometric labels may lie beyond even a fully extended arm.
    # Preserve the measured source slack instead of declaring impossible GT
    # to be an exactly attainable demonstration.
    return torch.maximum(lengths, (shoulder-gt_contacts).norm(dim=-1)).detach()+.01

def reach_excess(root, truth, contacts, budget):
    shoulders = root[:, :, None]+(truth[:, :, [16, 17]]-truth[:, :, :1]).detach()
    return F.relu((contacts-shoulders).norm(dim=-1)-budget)

def aligned_teacher(model, data):
    teacher = data.get('_gt_plan_teacher')
    if teacher is None:
        from mix.motion.gait.plan_aligned_flow import target
        _, teacher = target(model, data, model.last_gait_plan, model._encode_motion(data))
    from utils.body import native_from_motion
    with torch.no_grad():
        motion = teacher['teacher_motion'].detach()
        native = native_from_motion(model, motion, vertices=False)[1]
    return motion, native, teacher

def support_feasibility(model, data, truth):
    """A touchdown anchor stays fixed until that foot's next takeoff.

    Live gradients reach both continuous pelvis planning and sparse event
    position/timing. Body proportions are detached observations and cannot
    grow to make an unreachable plan appear valid.
    """
    plan = model.last_motion_plan
    table = model.last_gait_plan['book_table']
    valid = data['frame_valid'].to(truth)
    root = plan['position']
    end_root = sample(root, table['end'])
    axes = yaw_axes(sample(plan['rotation'], table['end']))
    offset = F.pad(table['landing'][..., :1], (0, 2))+F.pad(table['landing'][..., 1:], (2, 0))
    goal = end_root+(axes@offset[..., None]).squeeze(-1)
    feet = truth[:, :, 60:66].reshape(*valid.shape, 2, 3, 3).mean(-2)
    ground = data['ground_height'][:, None]
    marker_offset = (feet[..., 1]-(data['gt_sole_height']+ground[..., None])).detach()
    bi = torch.arange(len(root), device=root.device)[:, None]
    ki = torch.arange(table['end'].shape[1], device=root.device)[None]
    side = table['side']
    marker_y = sample(marker_offset, table['end'])[bi, ki, side]
    goal = torch.stack((goal[..., 0], ground+marker_y, goal[..., 2]), -1)
    ankle_offset = sample(truth[:, :, [7, 8]]-feet, table['end'])[bi, ki, side].detach()
    ankle = goal+ankle_offset
    hips = root[:, :, None]+(truth[:, :, [1, 2]]-truth[:, :, :1]).detach()
    selected_hip = hips[:, :, None].expand(-1, -1, side.shape[1], -1, -1).gather(
        3, side[:, None, :, None, None].expand(-1, valid.shape[1], -1, 1, 3)).squeeze(3)
    length = data['leg_chain_length_m'].detach()
    selected_length = length[:, :, None].expand(-1, -1, side.shape[1], -1).gather(
        3, side[:, None, :, None].expand(-1, valid.shape[1], -1, 1)).squeeze(3)
    excess = F.relu((selected_hip-ankle[:, None]).norm(dim=-1)-selected_length-.01)
    clock = torch.arange(valid.shape[1], device=root.device, dtype=root.dtype)[None, :, None]
    next_start = torch.cat((table['start'][:, 2:], valid.sum(1)[:, None].expand(-1, 2)), 1)
    # No gradient to gate/count: deleting an event cannot erase its cost.
    weight = torch.sigmoid((clock-table['end'][:, None])/2.)
    weight = weight*torch.sigmoid((next_start[:, None]-clock)/2.)
    weight = weight*table['active'].detach()[:, None]*valid[..., None]
    return mean(huber(excess/.05, 1.), weight)

def losses(model, motion, native, data):
    world = world_points(native, data)
    truth = world_points(data['native_joints'].detach(), data)
    valid = data['frame_valid'].to(world)
    edge = boundary_mask(valid)
    plan = model.last_motion_plan
    root, gt_root = world[:, :, 0], truth[:, :, 0]
    gt_contacts = world_points(data['contact_points'].squeeze(2), data).detach()
    contacts = world_points(data.get('conditioning_contact_points', data['contact_points']).squeeze(2), data).detach()
    active = data.get('conditioning_contact_valid', data['contact_valid']).squeeze(2).detach()*valid[..., None]
    # A false positive has no GT contact budget: use measured anatomical chain.
    shoulder = truth[:, :, [16, 17]]
    budget = arm_budget(truth, torch.where(data['contact_valid'].squeeze(2)[..., None]>.5,
                                         gt_contacts, shoulder))
    values = dict(root_endpoint=mean(huber(root-gt_root, .025), edge),
        plan_endpoint=mean(huber(plan['position']-gt_root, .025), edge),
        plan_relative=mean(huber((plan['position'][0::2]-plan['position'][1::2])
                                  -(gt_root[0::2]-gt_root[1::2]), .05), valid[0::2]),
        root_reach=mean(huber(reach_excess(root, truth, contacts, budget)/.05, 1.), active),
        plan_reach=mean(huber(reach_excess(plan['position'], truth, contacts, budget)/.05, 1.), active),
        plan_support=support_feasibility(model, data, truth))
    reliability = torch.exp(-((plan['position'].detach()-gt_root).norm(dim=-1)/.15).square())
    # Fixed denominator: do not divide away the small confidence when every
    # plan is still poor during initialization.
    values['root_plan_agreement'] = mean(
        huber(root-plan['position'].detach(),.05)*reliability[...,None],valid)

    teacher_motion, teacher_native, teacher = aligned_teacher(model, data)
    teacher_world = world_points(teacher_native, data)
    relative = world[:, :, 1:22]-world[:, :, :1]
    target_relative = teacher_world[:, :, 1:22]-teacher_world[:, :, :1]
    # Upper body keeps the recorded clock. The detached teacher re-times only
    # the legs to the SAME sparse plan consumed by Flow and the executor.
    leg = [1, 2, 4, 5, 7, 8, 10, 11]
    values['leg_teacher'] = mean(huber(relative[:, :, [j-1 for j in leg]]
                                     -target_relative[:, :, [j-1 for j in leg]], .03), valid)
    fps = model.motion_fps
    pair = valid[:, 1:]*valid[:, :-1]
    triple = pair[:, 1:]*valid[:, :-2]
    # Include first/last valid derivatives; never bridge padding or a gap.
    vel = (relative[:, 1:]-relative[:, :-1])*fps
    gt_vel = (target_relative[:, 1:]-target_relative[:, :-1])*fps
    values['body_velocity'] = mean(huber(vel-gt_vel, .25), pair)
    values['body_acceleration'] = mean(huber(torch.diff(vel-gt_vel, dim=1)*fps, 2.), triple)
    rot = model.rotations(motion)[:, :, :22]
    gt_rot = model.rotations(teacher_motion)[:, :, :22].detach()
    angular = matrix_to_axis_angle(rot[:, :-1].transpose(-1,-2)@rot[:, 1:])*fps
    gt_angular = matrix_to_axis_angle(gt_rot[:, :-1].transpose(-1,-2)@gt_rot[:, 1:])*fps
    values['angular_velocity'] = mean(huber(angular-gt_angular, .5), pair)
    values['angular_acceleration'] = mean(huber(torch.diff(angular-gt_angular, dim=1)*fps, 2.), triple)
    model.last_repair_diagnostics = dict(
        teacher_unreachable_fraction=float(mean((teacher['reach_error']>.015).float(), valid).detach()),
        active_reach_excess_m=float(mean(reach_excess(root, truth, contacts, budget), active).detach()))
    return {'repair_'+k+'_loss': v*model.repair_weights[k] for k,v in values.items()}
