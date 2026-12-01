import torch

import torch.nn.functional as F

@torch.no_grad()
def targets(truth, sole, valid, contact_valid, fps, cfg, event_target=None):
    valid = valid.bool()
    contact = (contact_valid.detach().flatten(2) > .5).any(-1) & valid
    horizon = max(0, round(cfg.get('contact_settle_lookahead_s', .4) * fps))
    # Current or upcoming contact, never expand into padded/invalid frames.
    upcoming = contact.clone()
    reachable = valid.clone()
    for offset in range(1, min(horizon + 1, valid.shape[1])):
        reachable[:, :-offset] &= valid[:, offset:]
        upcoming[:, :-offset] |= contact[:, offset:] & reachable[:, :-offset]
    feet = truth.detach()[:, :, 60:66].reshape(*valid.shape, 2, 3, 3)
    radius = max(1, round(cfg.get('contact_settle_window_s', .2) * fps / 2))
    width = radius * 2 + 1
    # Test all heel/toe points, including vertical motion: toe pivots are not
    # a stationary foot. Vertical pelvis motion (bending) is deliberately free.
    points = feet.flatten(2).transpose(1, 2)
    hi = F.max_pool1d(points, width, stride=1, padding=radius)
    lo = -F.max_pool1d(-points, width, stride=1, padding=radius)
    span = (hi-lo).transpose(1, 2).reshape(*valid.shape, 2, 3, 3).norm(dim=-1).amax(dim=(-1,-2))
    grounded = (sole.detach().abs() <= cfg.get('contact_settle_ground_m', .03)).all(-1)
    enough = F.avg_pool1d(valid.float()[:, None], width, stride=1, padding=radius)[:, 0] > .999
    quiet = span <= cfg.get('contact_settle_span_m', .025)
    planted = -F.max_pool1d(-grounded.float()[:, None], width, stride=1, padding=radius)[:, 0] > .5
    mask = valid & enough & quiet & planted & upcoming
    # Respect existing GT event teaching. Ambiguous intervals are excluded
    # instead of asking the same planner to both lift and stand at once.
    ambiguous = torch.zeros_like(mask)
    if event_target is not None:
        t = torch.arange(valid.shape[1], device=valid.device)[None, :, None]
        active = torch.arange(event_target['start'].shape[1], device=valid.device)[None] < event_target['count'][:, None]
        ambiguous = (((t >= event_target['start'][:, None]-1)
                      & (t <= event_target['end'][:, None]+1)) & active[:, None]).any(-1)
    stationary = valid & enough & quiet & planted & ~ambiguous
    return dict(mask=mask & ~ambiguous, stationary_mask=stationary,
                contact_context=upcoming, quiet=quiet & planted,
                excluded_gt_swing=mask & ambiguous)

def losses(model, plan, truth, sole, valid, data, target):
    cfg = model.joint_sparse_plan_settings
    if not (cfg.get('contact_settle_weight', 0.) or cfg.get('idle_planning_weight', 0.)):
        zero = plan['book_table']['start'].sum() * 0
        return zero, zero
    if data is None or sole is None:
        raise ValueError('Contact settling requires cached GT joints, soles and GT contact_valid')
    labels = targets(truth, sole, valid, data['contact_valid'], model.motion_fps, cfg, target)
    # Soft occupancy uses ALL proposal slots, including proposals hidden by a
    # rounded count. Times and count probabilities both receive gradients.
    table = plan['book_table']
    t = torch.arange(valid.shape[1], device=truth.device, dtype=truth.dtype)[None, :, None]
    occupancy = ((torch.sigmoid((t-table['start'][:, None])/1.25)
                 - torch.sigmoid((t-table['end'][:, None])/1.25))
                 * table['active_probability'][:, None]).sum(-1)
    # log(1 + occupancy) supplies a smooth non-saturating penalty near zero.
    # Vertical-phase supervision takes precedence; do not charge the same
    # standing frame again through contact/noncontact stationarity.
    vertical = target.get('_root_vertical_mask', torch.zeros_like(valid, dtype=torch.bool)) if target is not None else torch.zeros_like(valid, dtype=torch.bool)
    mask = (labels['mask'] & ~vertical).to(occupancy)
    penalty = torch.log1p(occupancy.clamp_min(0))
    cost = (penalty * mask).sum() / mask.sum().clamp_min(1)
    # The general idle penalty also applies away from contact. Do not charge
    # the same frames twice when the stronger contact-settling term is active.
    idle_mask = labels['stationary_mask'] & ~vertical
    if cfg.get('contact_settle_weight', 0.):
        idle_mask = idle_mask & ~labels['mask']
    idle_mask = idle_mask.to(occupancy)
    idle_cost = (penalty * idle_mask).sum() / idle_mask.sum().clamp_min(1)
    model.last_contact_settle_metrics = dict(
        target_frames=int(mask.sum()), valid_frames=int(valid.sum()),
        excluded_gt_swing_frames=int(labels['excluded_gt_swing'].sum()),
        mean_swing_occupancy=float((occupancy.detach()*mask).sum()/mask.sum().clamp_min(1)),
        loss=float(cost.detach()), idle_target_frames=int(idle_mask.sum()),
        idle_loss=float(idle_cost.detach()),
        idle_swing_occupancy=float((occupancy.detach()*idle_mask).sum()/idle_mask.sum().clamp_min(1)))
    return cost, idle_cost
