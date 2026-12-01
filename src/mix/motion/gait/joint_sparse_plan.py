"""Optional event-wise root and foot placement in one spatial plan."""
import math

import torch
from torch import nn
import torch.nn.functional as F

from mix.motion.gait.strict_step_plan import sample
from mix.motion.gait.trajectory_step_plan import yaw_axes, local_xz


def enabled(model):
    return bool(getattr(model, 'joint_sparse_plan_enabled', False))


def init(model, config):
    model.joint_sparse_plan_enabled = bool(getattr(config, 'joint_sparse_plan_enabled', False))
    if not model.joint_sparse_plan_enabled:
        return
    if not model.event_book_enabled or not model.root_plan_enabled:
        raise ValueError('Joint sparse planning requires event and root planning')
    settings = dict(getattr(config, 'joint_sparse_plan_settings', {}))
    defaults = dict(root_adjust_m=.20, stride_ratio=1.25, stride_slack_m=.05,
                    stride_min_ratio=.85, stride_min_slack_m=.03,
                    root_weight=2., landing_weight=2., stride_weight=4.,
                    budget_weight=4., correction_weight=.1,
                    moving_root_threshold_m=.10, moving_foot_threshold_m=.10,
                    moving_stride_floor_m=0., moving_project_min_m=0.,
                    moving_project_threshold_m=.12, quiet_root_threshold_m=.05,
                    quiet_foot_threshold_m=.08, stationary_weight=0.,
                    reject_grounded_shuffle=False, real_start_stride_loss=False,
                    match_side_geometry=False, idle_step_weight=0., progress_weight=0.,
                    min_plan_step_m=0., step_rejection_weight=0., contact_settle_weight=0., idle_planning_weight=0., root_vertical_stance_weight=0.)
    model.joint_sparse_plan_settings = {**defaults, **settings}
    if settings.get('root_vertical_actual_timing', False) and not settings.get('root_vertical_plan_v2',False):
        raise ValueError('Actual stance timing requires independent-duration vertical plan v2')
    if settings.get('root_vertical_plan_v2', False):
        if not getattr(model, 'walkpredict_v3_enabled', False) or (
                settings.get('root_vertical_no_step_enabled', True)
                and settings.get('root_vertical_stance_weight', 0.) <= 0):
            raise ValueError('Vertical plan v2 requires v3 execution and canonical root-vertical GT targets')
        model.event_book_head.enable_vertical_planning()
    # Retired hard event deletion must not return through a saved config.
    model.joint_sparse_plan_settings.update(min_plan_step_m=0., step_rejection_weight=0.)
    if any(not math.isfinite(float(v)) or float(v) < 0
           for v in model.joint_sparse_plan_settings.values()):
        raise ValueError('Invalid joint sparse plan setting')
    model.joint_sparse_spatial = nn.Linear(128, 5)
    nn.init.zeros_(model.joint_sparse_spatial.weight)
    nn.init.zeros_(model.joint_sparse_spatial.bias)
    with torch.no_grad():
        model.joint_sparse_spatial.weight[2:4].copy_(model.event_book_head.events.weight[3:5])
        model.joint_sparse_spatial.bias[2:4].copy_(model.event_book_head.events.bias[3:5])
        model.joint_sparse_spatial.bias[4] = -.1
    model.joint_sparse_project = nn.Linear(2, model.latent_dim, bias=False)
    nn.init.zeros_(model.joint_sparse_project.weight)


def write(model, book, table, valid):
    """Share each event query for the root endpoint and its foot placement."""
    cfg = model.joint_sparse_plan_settings
    spatial = model.joint_sparse_spatial(book['event_features'])
    root_delta = cfg['root_adjust_m'] * torch.tanh(spatial[..., :2])
    base = model.last_motion_plan
    endpoint = sample(base['position'], table['end'])
    axes = yaw_axes(sample(base['rotation'], table['end']))
    world_delta = torch.stack((root_delta[..., 0], torch.zeros_like(root_delta[..., 0]),
                               root_delta[..., 1]), -1)
    anchor = endpoint + (axes @ world_delta[..., None]).squeeze(-1)
    budget = .05 + 1.45 * torch.sigmoid(spatial[..., 4])
    written = dict(table, root_anchor=anchor, landing=spatial[..., 2:4],
                   stride_budget=budget)
    return written, root_delta


def project(model, table):
    """Keep each foot goal within its own predicted step budget."""
    cfg = model.joint_sparse_plan_settings
    base = model.last_motion_plan
    start = sample(base['position'], table['start'])
    start_axes = yaw_axes(sample(base['rotation'], table['start']))
    end_axes = yaw_axes(sample(base['rotation'], table['end']))
    side = table['side']
    sign = 1 - 2 * side.to(start)
    initial_local = torch.stack((.11 * sign, torch.zeros_like(sign),
                                 torch.zeros_like(sign)), -1)
    initial = start + (start_axes @ initial_local[..., None]).squeeze(-1)
    goals, offsets, effective_budgets = [], [], []
    for k in range(table['end'].shape[1]):
        anchor = table['root_anchor'][:, k]
        launch = initial[:, k] if k < 2 else goals[k - 2]
        launch_local = local_xz(launch - anchor, end_axes[:, k])
        desired = table['landing'][:, k]
        minimum_lateral = .06
        boundary = sign[:, k] * minimum_lateral
        minimum_budget = (minimum_lateral - sign[:, k] * launch_local[:, 0]).clamp_min(0)
        budget = torch.maximum(table['stride_budget'][:, k], minimum_budget + 1e-4)
        motion = desired - launch_local
        distance = motion.norm(dim=-1)
        scale = (budget / distance.clamp_min(1e-6)).clamp(max=1.)
        bounded_local = launch_local + motion * scale[..., None]
        outside = sign[:, k] * bounded_local[:, 0] < minimum_lateral
        z_radius = (budget.square() - (boundary - launch_local[:, 0]).square()).clamp_min(0).sqrt()
        boundary_z = torch.maximum(torch.minimum(desired[:, 1], launch_local[:, 1] + z_radius),
                                    launch_local[:, 1] - z_radius)
        bounded_local = torch.stack((torch.where(outside, boundary, bounded_local[:, 0]),
                                     torch.where(outside, boundary_z, bounded_local[:, 1])), -1)
        if cfg.get('moving_project_min_m', 0.) > 0:
            root_travel = (sample(base['position'], table['end'][:, k:k+1])
                           - sample(base['position'], table['start'][:, k:k+1]))[:, 0]
            local_travel = local_xz(root_travel, end_axes[:, k])
            forward = local_travel[:, 1]
            moving = ((table['active'][:, k] > .5)
                      & (local_travel.norm(dim=-1) >= cfg.get('moving_project_threshold_m', .12))
                      & (forward.abs() >= local_travel[:, 0].abs()))
            advance = forward.sign() * (bounded_local[:, 1] - launch_local[:, 1])
            required = cfg['moving_project_min_m']
            new_z = launch_local[:, 1] + forward.sign() * required
            bounded_local = torch.stack((bounded_local[:, 0],
                torch.where(moving & (advance < required), new_z, bounded_local[:, 1])), -1)
            budget = torch.maximum(budget, (bounded_local - launch_local).norm(dim=-1))
        local = torch.stack((bounded_local[:, 0], torch.zeros_like(budget), bounded_local[:, 1]), -1)
        bounded = anchor + (end_axes[:, k] @ local[..., None]).squeeze(-1)
        goals.append(bounded)
        offsets.append(bounded_local)
        effective_budgets.append(budget)
    return dict(table, landing=torch.stack(offsets, 1),
                effective_stride_budget=torch.stack(effective_budgets, 1),
                stride_start=torch.stack([initial[:, k] if k < 2 else goals[k - 2]
                                          for k in range(len(goals))], 1))


def condition(model, plan):
    delta = plan['sparse_root_delta']
    per_frame = torch.einsum('btk,bkd->btd', plan['event_weights'], delta)
    return model.joint_sparse_project(per_frame.detach())


@torch.no_grad()
def prune_nonsteps(model, target, data, native):
    """Remove cached heel pivots and tiny foot shifts before teaching event order."""
    if not model.joint_sparse_plan_settings.get('reject_grounded_shuffle', False):
        return target
    if target.get('_nonsteps_pruned', False):
        return target
    from mix.motion.gait.locomotion import world_points
    world = world_points(native.detach(), data)
    feet = world[:, :, [60, 61, 62, 63, 64, 65]].reshape(*world.shape[:2], 2, 3, 3).mean(-2)
    toes = world[:, :, [60, 61, 63, 64], 1].reshape(*world.shape[:2], 2, 2)
    sole = data['gt_sole_height'].detach()
    result = dict(target)
    keys = ('start', 'peak', 'end', 'landing', 'height', 'censored')
    for key in ('count', 'first', *keys):
        result[key] = target[key].clone()
    for b in range(len(feet)):
        length = int(data['frame_valid'][b].sum())
        retained = []
        for k in range(int(target['count'][b])):
            a = max(0, min(length - 1, int(target['start'][b, k])))
            z = max(a, min(length - 1, int(target['end'][b, k])))
            side = int((target['first'][b] + k) % 2)
            foot_shift = (feet[b, z, side, [0, 2]] - feet[b, a, side, [0, 2]]).norm()
            toe_lift = (toes[b, a:z + 1, side].amax(0)
                        - toes[b, a:z + 1, side].amin(0)).amax()
            sole_lift = sole[b, a:z + 1, side].amax()
            partial_start, partial_end = target['censored'][b, k].bool().tolist()
            # An unfinished swing has no measured landing yet; do not call it
            # an in-place step just because the clip ended before touchdown.
            no_relocation = foot_shift < .06 and not (partial_start or partial_end)
            grounded_pivot = sole_lift < .01 and toe_lift < .025 and not partial_end
            if no_relocation or grounded_pivot:
                continue
            retained.append(k)
        # The current event schema alternates by index. Never merge separate
        # same-foot swings across a deleted opposite event into a long hover.
        # Retain the ambiguous intervening events until the schema can express
        # their true sides; clear prefix/suffix false events can still be removed.
        safe = []
        for k in retained:
            if safe and (k - safe[-1]) % 2 == 0:
                safe.extend(range(safe[-1] + 1, k))
            safe.append(k)
        groups = [(int((target['first'][b] + k) % 2), [k]) for k in safe]
        for key in keys:
            result[key][b].zero_()
        result['count'][b] = len(groups)
        result['first'][b] = groups[0][0] if groups else 0
        for i, (_, indices) in enumerate(groups):
            first, last = indices[0], indices[-1]
            peak = max(indices, key=lambda k: float(target['height'][b, k]))
            result['start'][b, i] = target['start'][b, first]
            result['peak'][b, i] = target['peak'][b, peak]
            result['end'][b, i] = target['end'][b, last]
            result['landing'][b, i] = target['landing'][b, last]
            result['height'][b, i] = target['height'][b, peak]
            result['censored'][b, i, 0] = target['censored'][b, first, 0]
            result['censored'][b, i, 1] = target['censored'][b, last, 1]
    result['_nonsteps_pruned'] = True
    # The count/path budget must not demand a step after all labels were
    # rejected. Root trajectory supervision remains separate and unchanged.
    result['travel'] = torch.where(result['count'] > 0, target['travel'],
                                    torch.zeros_like(target['travel']))
    return result


def idle_step_loss(model, table, truth, sole, valid, target=None):
    """An event needs both foot relocation and whole-foot lift evidence."""
    from mix.motion.gait.strict_step_plan import sample
    feet = truth[:, :, [60, 61, 62, 63, 64, 65]].reshape(*truth.shape[:2], 2, 3, 3).mean(-2).detach()
    toes = truth[:, :, [60, 61, 63, 64], 1].reshape(*truth.shape[:2], 2, 2).detach()
    fractions = (0., .25, .5, .75, 1.)
    times = [table['start'] + f * (table['end'] - table['start']) for f in fractions]
    sampled_toes = torch.stack([sample(toes, t) for t in times], -1)
    sampled_sole = torch.stack([sample(sole.detach(), t) for t in times], -1)
    bi = torch.arange(len(truth), device=truth.device)[:, None]
    ki = torch.arange(table['side'].shape[1], device=truth.device)[None]
    side = table['side']
    toe = sampled_toes[bi, ki, side]
    lift = torch.maximum(sampled_sole[bi, ki, side].amax(-1) / .01,
                         (toe.amax(-1) - toe.amin(-1)).amax(-1) / .025)
    ending = sample(feet, table['end'])[bi, ki, side]
    starting = sample(feet, table['start'])[bi, ki, side]
    shift = (ending[..., [0, 2]] - starting[..., [0, 2]]).norm(dim=-1)
    # Boundary protection comes from the immutable teacher. Predicted start/end
    # must not decide whether the predictor pays its own penalty: shifting the
    # start from frame +0.01 to -0.01 previously removed the entire loss.
    partial_start = torch.zeros_like(table['start'], dtype=torch.bool)
    partial_end = torch.zeros_like(partial_start)
    if target is not None:
        from mix.motion.gait.plan_gt_teacher import match_events
        for b in range(len(truth)):
            p = {k: v[b].detach().cpu() for k, v in table.items() if isinstance(v, torch.Tensor)}
            g = {k: v[b].detach().cpu() for k, v in target.items() if isinstance(v, torch.Tensor)}
            for k, j in match_events(p, g, int(valid[b].sum())):
                partial_start[b, k] = target['censored'][b, j, 0].bool()
                partial_end[b, k] = target['censored'][b, j, 1].bool()
    missing_shift = (1 - shift / .06).clamp(0, 1) * (~partial_start).to(shift)
    missing = torch.maximum((1 - lift).clamp(0, 1), missing_shift)
    visible = (~partial_end).to(missing)
    probability = table['active_probability'] * visible
    return (probability * missing).sum() / visible.sum().clamp_min(1)


def progress_loss(model, table, target, truth, valid):
    """A planned walking step must relocate the same foot along its GT direction.

    GT gives the training-only initial foot location, never a root +/-11cm
    surrogate. Later steps use the previous planned landing of that foot as a
    fixed reference so moving the earlier goal cannot pay this step's deficit.
    Order/side matching is necessary after the first erroneous event is removed.
    """
    from mix.motion.gait.plan_gt_teacher import match_events
    root = truth[:, :, 0].detach()
    feet = truth[:, :, [60, 61, 62, 63, 64, 65]].detach()
    feet = feet.reshape(*truth.shape[:2], 2, 3, 3).mean(-2)
    axes = yaw_axes(sample(model.last_motion_plan['rotation'].detach(), table['end']))
    local = torch.stack((table['landing'][..., 0], torch.zeros_like(table['end']),
                         table['landing'][..., 1]), -1)
    anchor = table['root_anchor']
    if 'position' in model.last_motion_plan:
        base = model.last_motion_plan['position']
        # New progress pressure belongs to the foot/spatial planner, not the
        # dense root trajectory. Preserve event-time and sparse-delta gradients.
        anchor = anchor - sample(base, table['end']) + sample(base.detach(), table['end'])
    goal = anchor + (axes @ local[..., None]).squeeze(-1)
    total = goal.sum() * 0
    count = 0
    for b in range(len(root)):
        p = {k: v[b].detach().cpu() for k, v in table.items() if isinstance(v, torch.Tensor)}
        g = {k: v[b].detach().cpu() for k, v in target.items() if isinstance(v, torch.Tensor)}
        for k, j in match_events(p, g, int(valid[b].sum())):
            if bool(target['censored'][b, j].any()):
                continue
            a, z = int(target['start'][b, j]), int(target['end'][b, j])
            z = min(z, int(valid[b].sum()) - 1)
            side = int(table['side'][b, k])
            vector = feet[b, z, side, [0, 2]] - feet[b, a, side, [0, 2]]
            length = vector.norm()
            if float(length) < .06:
                continue
            launch = feet[b, a, side] if k < 2 else goal[b, k - 2].detach()
            advance = ((goal[b, k, [0, 2]] - launch[[0, 2]]) * vector / length).sum()
            required = (length * .85 - .03).clamp_min(.06)
            deficit = F.relu(required - advance) / .05
            total = total + F.smooth_l1_loss(deficit, torch.zeros_like(deficit), beta=.5)
            count += 1
    return total / max(1, count)


def geometry(model, plan, target, truth):
    table = plan['book_table']
    cfg = model.joint_sparse_plan_settings
    root = truth[:, :, 0].detach()
    feet = truth[:, :, [60, 61, 62, 63, 64, 65]].detach()
    feet = feet.reshape(*truth.shape[:2], 2, 3, 3).mean(-2)
    gt_end = sample(root, target['end'])
    gt_launch = sample(feet, target['start'])
    gt_foot_end = sample(feet, target['end'])
    idx = torch.arange(table['end'].shape[1], device=root.device)[None].expand(len(root), -1)
    side = (target['first'][:, None] + idx) % 2
    bi = torch.arange(len(root), device=root.device)[:, None]
    matched_mask = None
    matched_censored = target['censored'][..., 1]
    if cfg.get('match_side_geometry', False):
        from mix.motion.gait.plan_gt_teacher import match_events
        mapping = torch.zeros_like(idx)
        matched_mask = torch.zeros_like(table['active'])
        for b in range(len(root)):
            p = {k: v[b].detach().cpu() for k, v in table.items() if isinstance(v, torch.Tensor)}
            g = {k: v[b].detach().cpu() for k, v in target.items() if isinstance(v, torch.Tensor)}
            for k, j in match_events(p, g, root.shape[1]):
                mapping[b, k] = j
                matched_mask[b, k] = 1
        gt_end = gt_end[bi, mapping]
        gt_launch = gt_launch[bi, mapping]
        gt_foot_end = gt_foot_end[bi, mapping]
        side = side[bi, mapping]
        matched_censored = matched_censored[bi, mapping]
    launch = gt_launch[bi, idx, side]
    touchdown = gt_foot_end[bi, idx, side]
    heading = yaw_axes(sample(model.last_motion_plan['rotation'], table['end']))
    offset = torch.stack((table['landing'][..., 0], torch.zeros_like(table['end']),
                          table['landing'][..., 1]), -1)
    goal = table['root_anchor'] + (heading @ offset[..., None]).squeeze(-1)
    stride_origin = (launch if model.joint_sparse_plan_settings.get('real_start_stride_loss', False)
                     else table['stride_start'])
    planned_stride = (goal[..., [0, 2]] - stride_origin[..., [0, 2]]).norm(dim=-1)
    gt_stride = (touchdown[..., [0, 2]] - launch[..., [0, 2]]).norm(dim=-1)
    limit = gt_stride * cfg['stride_ratio'] + cfg['stride_slack_m']
    mask = ((idx < target['count'][:, None]).to(root) if matched_mask is None else matched_mask)
    mask = mask * table['active'].detach() * (1 - matched_censored)
    return table, gt_end, touchdown, goal, planned_stride, gt_stride, limit, mask


def losses(model, plan, target, truth, valid, sole=None, data=None):
    """The GT foot stride bounds the planned stride; extra distance always costs."""
    from mix.motion.gait import plan_step_acceptance
    plan = plan_step_acceptance.proposals(plan)
    (table, gt_end, touchdown, goal, planned_stride, gt_stride, limit,
     mask) = geometry(model, plan, target, truth)
    denominator = mask.sum().clamp_min(1)
    robust = lambda value, scale: F.smooth_l1_loss(value / scale,
                      torch.zeros_like(value), beta=.5, reduction='none')
    root_error = robust(table['root_anchor'][..., [0, 2]] - gt_end[..., [0, 2]], .10).mean(-1)
    foot_error = robust(goal[..., [0, 2]] - touchdown[..., [0, 2]], .12).mean(-1)
    lower = (gt_stride * model.joint_sparse_plan_settings['stride_min_ratio']
             - model.joint_sparse_plan_settings['stride_min_slack_m']).clamp_min(0)
    cfg = model.joint_sparse_plan_settings
    if cfg.get('idle_step_weight', 0.) and sole is None:
        raise ValueError('Idle-step supervision requires immutable GT sole heights')
    root = truth[:, :, 0].detach()
    gt_root_travel = (sample(root, target['end'])[..., [0, 2]]
                      - sample(root, target['start'])[..., [0, 2]]).norm(dim=-1)
    moving = ((gt_root_travel >= cfg.get('moving_root_threshold_m', .10))
              & (gt_stride >= cfg.get('moving_foot_threshold_m', .10))).detach()
    lower = torch.where(moving, lower.clamp_min(cfg.get('moving_stride_floor_m', 0.)), lower)
    stride_error = robust(F.relu(planned_stride - limit) + F.relu(lower - planned_stride), .05)
    budget_target = limit.clamp(.05, 1.50)
    budget_error = robust(table['stride_budget'] - budget_target, .10)
    correction = plan['sparse_root_delta'].square().mean(-1)
    planned_root_travel = (sample(root, table['end'])[..., [0, 2]]
                           - sample(root, table['start'])[..., [0, 2]]).norm(dim=-1)
    gt_feet = truth[:, :, [60, 61, 62, 63, 64, 65]].detach()
    gt_feet = gt_feet.reshape(*truth.shape[:2], 2, 3, 3).mean(-2)
    bi = torch.arange(len(root), device=root.device)[:, None]
    ki = torch.arange(table['end'].shape[1], device=root.device)[None]
    side = table['side']
    planned_foot_travel = (sample(gt_feet, table['end'])[bi, ki, side, :][:, :, [0, 2]]
                           - sample(gt_feet, table['start'])[bi, ki, side, :][:, :, [0, 2]]).norm(dim=-1)
    quiet = (1 - planned_root_travel / cfg.get('quiet_root_threshold_m', .05)).clamp(0, 1)
    quiet *= (1 - planned_foot_travel / cfg.get('quiet_foot_threshold_m', .08)).clamp(0, 1)
    usable = sample(valid[..., None].to(root), table['end'])[..., 0].detach()
    stationary = (table['active_probability'] * quiet * usable).sum() / usable.sum().clamp_min(1)
    idle = (idle_step_loss(model, table, truth, sole, valid, target)
            if cfg.get('idle_step_weight', 0.) else truth.sum() * 0)
    progress = (progress_loss(model, table, target, truth, valid)
                if cfg.get('progress_weight', 0.) else truth.sum() * 0)
    rejection = (plan_step_acceptance.rejection_loss(model, plan)
                 if plan_step_acceptance.enabled(model) else truth.sum() * 0)
    from mix.motion.gait.contact_settle import losses as settle_losses
    settle, idle_planning = settle_losses(model, plan, truth, sole, valid, data, target)
    from mix.motion.gait.root_vertical_stance import loss as vertical_stance_loss
    vertical_stance = vertical_stance_loss(model, plan, target, truth, valid)
    from mix.motion.gait.vertical_plan import supervision as vertical_supervision
    vertical_state, vertical_timing = vertical_supervision(model, plan, target, valid)
    return dict(joint_root=(root_error * mask).sum() / denominator,
                joint_landing=(foot_error * mask).sum() / denominator,
                joint_stride=(stride_error * mask).sum() / denominator,
                joint_budget=(budget_error * mask).sum() / denominator,
                joint_correction=(correction * mask).sum() / denominator,
                joint_stationary=stationary, joint_idle_step=idle, joint_progress=progress,
                joint_step_rejection=rejection, joint_contact_settle=settle,
                joint_idle_planning=idle_planning, joint_root_vertical_stance=vertical_stance,
                joint_vertical_state=vertical_state, joint_vertical_timing=vertical_timing)


@torch.no_grad()
def diagnostics(model, plan, target, truth):
    from mix.motion.gait.plan_step_acceptance import proposals
    plan = proposals(plan)
    table, gt_end, touchdown, goal, planned_stride, gt_stride, limit, mask = (
        geometry(model, plan, target, truth))
    denominator = mask.sum().clamp_min(1)
    root_cm = (table['root_anchor'][..., [0, 2]] - gt_end[..., [0, 2]]).norm(dim=-1) * 100
    landing_cm = (goal[..., [0, 2]] - touchdown[..., [0, 2]]).norm(dim=-1) * 100
    excess_cm = (planned_stride - limit).clamp_min(0) * 100
    lower = (gt_stride * model.joint_sparse_plan_settings['stride_min_ratio']
             - model.joint_sparse_plan_settings['stride_min_slack_m']).clamp_min(0)
    cfg = model.joint_sparse_plan_settings
    root = truth[:, :, 0].detach()
    gt_root_travel = (sample(root, target['end'])[..., [0, 2]]
                      - sample(root, target['start'])[..., [0, 2]]).norm(dim=-1)
    moving = (gt_root_travel >= cfg.get('moving_root_threshold_m', .10)) & (
        gt_stride >= cfg.get('moving_foot_threshold_m', .10))
    lower = torch.where(moving, lower.clamp_min(cfg.get('moving_stride_floor_m', 0.)), lower)
    shortfall_cm = (lower - planned_stride).clamp_min(0) * 100
    projected_stride = (goal[..., [0, 2]] - table['stride_start'][..., [0, 2]]).norm(dim=-1)
    budget_excess_cm = (projected_stride - table['effective_stride_budget']).clamp_min(0) * 100
    budget_expansion_cm = (table['effective_stride_budget'] - table['stride_budget']) * 100
    sign = 1 - 2 * table['side'].to(goal)
    lateral = sign * table['landing'][..., 0]
    average = lambda x: float((x * mask).sum() / denominator)
    return dict(events=int(mask.sum()), root_error_cm=average(root_cm),
                landing_error_cm=average(landing_cm),
                gt_stride_cm=average(gt_stride * 100),
                planned_stride_cm=average(planned_stride * 100),
                predicted_budget_cm=average(table['stride_budget'] * 100),
                budget_excess_cm=average(budget_excess_cm),
                budget_expansion_cm=average(budget_expansion_cm),
                crossed_centerline_rate=average((lateral < 0).to(mask)),
                narrow_foot_rate=average((lateral < .06).to(mask)),
                excess_stride_cm=average(excess_cm),
                excess_stride_rate=average((excess_cm > 0).to(mask)),
                shortfall_stride_cm=average(shortfall_cm),
                shortfall_stride_rate=average((shortfall_cm > 0).to(mask)),
                moving_step_rate=average(moving.to(mask)),
                moving_step_shortfall_rate=average(((shortfall_cm > 0) & moving).to(mask)))


def weighted_loss(model, terms):
    cfg = model.joint_sparse_plan_settings
    return (cfg['root_weight'] * terms['joint_root']
            + cfg['landing_weight'] * terms['joint_landing']
            + cfg['stride_weight'] * terms['joint_stride']
            + cfg['budget_weight'] * terms['joint_budget']
            + cfg['correction_weight'] * terms['joint_correction']
            + cfg.get('stationary_weight', 0.) * terms['joint_stationary']
            + cfg.get('idle_step_weight', 0.) * terms['joint_idle_step']
            + cfg.get('progress_weight', 0.) * terms['joint_progress']
            + cfg.get('step_rejection_weight', 0.) * terms['joint_step_rejection']
            + cfg.get('contact_settle_weight', 0.) * terms['joint_contact_settle']
            + cfg.get('idle_planning_weight', 0.) * terms['joint_idle_planning']
            + cfg.get('root_vertical_stance_weight', 0.) * terms['joint_root_vertical_stance']
            + cfg.get('root_vertical_state_weight', 0.) * terms['joint_vertical_state']
            + cfg.get('root_vertical_timing_weight', 0.) * terms['joint_vertical_timing'])
