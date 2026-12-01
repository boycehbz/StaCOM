"""Reject ineffective sparse foot-placement proposals before execution.

This is an opt-in planner output rule, not a pose/IK correction. Supervision
keeps the original proposals so rejected events cannot erase their own loss.
"""
import torch
import torch.nn.functional as F
from mix.motion.gait import event_book as eb
from mix.motion.gait.strict_step_plan import sample
from mix.motion.gait.trajectory_step_plan import yaw_axes


def enabled(model):
    return (getattr(model, 'joint_sparse_plan_enabled', False)
            and model.joint_sparse_plan_settings.get('min_plan_step_m', 0.) > 0)


def proposals(plan):
    return plan.get('proposal_plan', plan)


def select(model, table):
    """Return accepted indices and diagnostics, keeping original time/side.

    Rejected points never advance the remembered foot anchor. Retained events
    must still alternate. A following same-side proposal waits for a valid
    opposite-side proposal instead of silently relabeling a left step right.
    """
    cfg = model.joint_sparse_plan_settings
    base = model.last_motion_plan
    axes = yaw_axes(sample(base['rotation'].detach(), table['end']))
    anchor = table['root_anchor']
    # Neither translating nor turning the dense root can pay the new penalty.
    if 'position' in base:
        anchor = anchor - sample(base['position'], table['end']) + sample(base['position'].detach(), table['end'])
    local = torch.stack((table['landing'][..., 0], torch.zeros_like(table['end']),
                         table['landing'][..., 1]), -1)
    goals = anchor + (axes @ local[..., None]).squeeze(-1)
    bsize, slots = table['start'].shape
    keep = torch.zeros_like(table['active'], dtype=torch.bool)
    reason = torch.zeros_like(table['side'])  # 1 short, 2 repeat side, 3 budget
    rows, launches, distances = [], [], []
    for b in range(bsize):
        last = [None, None]
        last_side = None
        ids, launch_row, distance_row = [], [], []
        for k in range(slots):
            side = int(table['side'][b, k])
            # At first occurrence only, preserve the existing initial stance
            # estimate. It is not a measured foot; see report limitations.
            if last[side] is None:
                last[side] = table['stride_start'][b, k].detach()
            start = last[side]
            distance = (goals[b, k, [0, 2]] - start[[0, 2]]).norm()
            launch_row.append(start)
            distance_row.append(distance)
            if not bool(table['active'][b, k].detach() > .5):
                continue
            if float(distance.detach()) + 1e-7 < cfg['min_plan_step_m']:
                reason[b, k] = 1
            elif last_side == side:
                reason[b, k] = 2
            elif ('effective_stride_budget' in table and
                  float(distance.detach()) > float(table['effective_stride_budget'][b, k].detach()) + 1e-5):
                reason[b, k] = 3
            else:
                keep[b, k] = True
                ids.append(k)
                last[side] = goals[b, k].detach()
                last_side = side
        rows.append(ids)
        launches.append(torch.stack(launch_row))
        distances.append(torch.stack(distance_row))
    mapping = torch.zeros_like(table['side'])
    count = keep.sum(-1)
    for b, ids in enumerate(rows):
        if ids:
            mapping[b, :len(ids)] = torch.as_tensor(ids, device=mapping.device)
    return dict(mapping=mapping, accepted=keep, reason=reason, count=count,
                distance=torch.stack(distances), launch=torch.stack(launches), goal=goals)


def rejection_loss(model, plan):
    """Raw proposals still pay for insufficient relocation after rejection."""
    plan = proposals(plan)
    table = plan['book_table']
    selection = select(model, table)
    deficit = F.relu(model.joint_sparse_plan_settings['min_plan_step_m'] - selection['distance']) / .03
    cost = F.smooth_l1_loss(deficit, torch.zeros_like(deficit), beta=.5, reduction='none')
    probability = table['active_probability']
    return (cost * probability).sum() / table['active'].sum().clamp_min(1)


def apply(model, plan, valid):
    if not enabled(model):
        return plan
    raw = proposals(plan)
    table = raw['book_table']
    chosen = select(model, table)
    mapping = chosen['mapping']
    batch = torch.arange(len(mapping), device=mapping.device)[:, None]
    active = (torch.arange(mapping.shape[1], device=mapping.device)[None] < chosen['count'][:, None]).to(table['active'])

    def gather(value):
        if isinstance(value, torch.Tensor) and value.ndim >= 2 and value.shape[:2] == mapping.shape:
            return value[batch, mapping]
        return value

    def compact(original):
        result = {k: gather(v) for k, v in original.items()}
        result['active'] = active
        result['gates'] = gather(original['gates']) * active
        result['active_probability'] = gather(original['active_probability']) * active
        result['count'] = chosen['count']
        result['stride_start'] = gather(chosen['launch'])
        result['source_event_index'] = torch.where(active.bool(), mapping, -1)
        return result

    accepted = compact(table)
    result = dict(raw)
    result.update(eb.rasterize(accepted, valid.shape[1], valid))
    result['book_table'] = accepted
    if 'base_book_table' in raw:
        result['base_book_table'] = compact(raw['base_book_table'])
    for name in ('sparse_root_delta', 'execution_height', 'raw_execution_height', 'landing_adjustment'):
        if name in raw:
            result[name] = gather(raw[name])
    if 'execution_residual' in raw:
        # A rejected event must not leave a separate residual lift command.
        old_swing = raw['state'][..., 1:].sum((-1, -2))
        new_swing = result['state'][..., 1:].sum((-1, -2))
        removed = (old_swing - new_swing).detach().clamp(0, 1)
        result['execution_residual'] = raw['execution_residual'] * (1-removed[..., None])
    result['proposal_plan'] = raw
    result['step_acceptance'] = chosen
    return result
