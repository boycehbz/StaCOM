"""A single fixed world-space landing region for each planned step."""
import torch
import torch.nn.functional as F

from mix.motion.gait.trajectory_step_plan import yaw_axes, local_xz


def enabled(model):
    return bool(getattr(model, 'v3_plan_authority_settings', {}).get('unified_landing', False))


def radius(model):
    return float(model.v3_plan_authority_settings.get('landing_radius_m', .05))


def event_goals(feet, plan, rotation, valid, root=None, settings=None):
    """Resolve offsets once from the launch support and planned world heading."""
    table = plan['book_table']
    if settings and settings.get('root_anchored_landing', False):
        from mix.motion.gait.root_landing_plan import goals
        result = goals(table, root, rotation, settings)
        # Pelvis-relative XZ must never turn into a pelvis-height foot target.
        from mix.motion.gait.strict_step_plan import sample
        launch = sample(feet.detach(), table['start'])
        bi = torch.arange(len(feet),device=feet.device)[:,None]
        ki = torch.arange(table['start'].shape[1],device=feet.device)[None]
        result[...,1] = launch[bi,ki,1-table['side'],1]
        return result.detach()
    axes = yaw_axes(rotation.detach())
    goals = feet.new_zeros(*table['landing'].shape[:2], 3)
    for b in range(len(feet)):
        n = int(valid[b].sum())
        for k in range(int(table['count'][b])):
            a = max(0, min(n - 1, int(table['start'][b, k])))
            side = int(table['side'][b, k])
            offset = feet.new_zeros(3)
            offset[[0, 2]] = table['landing'][b, k].detach()
            goals[b, k] = feet[b, a, 1 - side].detach() + axes[b, a] @ offset
    return goals.detach()


def event_at_support_start(table, b, side, start, n):
    for k in range(int(table['count'][b])):
        if int(table['side'][b, k]) == side and float(table['end'][b, k]) <= n - 1:
            if abs(start - int(torch.ceil(table['end'][b, k]))) <= 1:
                return k
    return None


def region_cost(point, goal, tolerance):
    error = (point[..., [0, 2]] - goal[..., [0, 2]]).norm(dim=-1)
    return F.smooth_l1_loss(F.relu(error - tolerance) / .05,
                            torch.zeros_like(error), beta=.5, reduction='none')


def canonical_gt_target(model, target, data, native):
    if target.get('_root_vertical_stance', False):
        return target
    target = _canonical_gt_target(model, target, data, native)
    from mix.motion.gait.root_vertical_stance import relabel
    return relabel(model, target, data, native)


def _canonical_gt_target(model, target, data, native):
    """Convert legacy cached labels to launch-support coordinates in memory."""
    if model.v3_plan_authority_settings.get('root_anchored_landing', False):
        from mix.motion.gait.root_landing_plan import canonical_target
        target=canonical_target(model, target, data, native)
        from mix.motion.gait import joint_sparse_plan
        if joint_sparse_plan.enabled(model):
            target=joint_sparse_plan.prune_nonsteps(model, target, data, native)
        if model.v3_plan_authority_settings.get('bend_quiet_plan_enabled',False):
            from mix.motion.gait.strict_step_plan import effective_demands
            from mix.motion.gait.locomotion import world_points
            count,travel=effective_demands(model,target,world_points(native.detach(),data),
                                           data['frame_valid'],data.get('ground_height',model.ground_height))
            # Zero-step clips can be represented exactly by the alternating
            # event book; mixed clips keep their original event order.
            zero=(count==0)&(target['count']>0)
            if zero.any():
                target=dict(target,count=torch.where(zero,count,target['count']),
                            travel=torch.where(zero,travel,target['travel']))
        return target
    if not enabled(model) or target.get('_launch_support_landing', False):
        return target
    from mix.motion.gait.locomotion import world_points
    feet = world_points(native.detach(), data)[:, :, [60, 61, 62, 63, 64, 65]]
    feet = feet.reshape(*feet.shape[:2], 2, 3, 3).mean(-2)
    from utils.rotation_conversions import axis_angle_to_matrix
    frame = data['motion_frame'][..., :3, :3]
    pose = data['pose']
    root_axis_angle = pose[:, :, 0, :3] if pose.ndim == 4 else pose[:, :, :3]
    rotation = frame @ axis_angle_to_matrix(root_axis_angle.detach())
    axes = yaw_axes(rotation)
    landing = target['landing'].detach().clone()
    for b in range(len(feet)):
        n = int(data['frame_valid'][b].sum())
        for k in range(int(target['count'][b])):
            a = max(0, min(n - 1, int(target['start'][b, k])))
            z = max(0, min(n - 1, int(target['end'][b, k])))
            side = int((target['first'][b] + k) % 2)
            offset = local_xz(feet[b, z, side] - feet[b, a, 1 - side], axes[b, a])
            sign = 1 if side == 0 else -1
            landing[b, k] = torch.stack((sign * (sign * offset[0]).clamp_min(.12), offset[1]))
    return dict(target, landing=landing, _launch_support_landing=True)


def duration_cost(plan, valid, fps=30., max_swing_s=1.2,
                  max_rise_s=.8, max_lower_s=.67):
    table = plan['book_table']
    active = table['active']
    end_of_clip = valid.sum(1)[:, None] - 1
    # Penalize an overdue swing even when its claimed touchdown is off-screen.
    observable = (table['start'] >= 0) & (table['start'] < end_of_clip)
    mask = active * observable.to(active)
    # Use the predicted touchdown, including off-screen events, so the loss
    # can move an overdue end earlier instead of only moving takeoff later.
    end = table['end']
    peak = table['peak']
    duration = end - table['start']
    rising = peak - table['start']
    lowering = end - peak
    excess = (F.relu(duration / fps - max_swing_s).square()
              + F.relu(rising / fps - max_rise_s).square()
              + F.relu(lowering / fps - max_lower_s).square())
    return (excess * mask).sum() / mask.sum().clamp_min(1)
