import torch

from torch.nn import functional as F

def actor_mean(value, mask):
    mask = torch.broadcast_to(mask, value.shape).to(value)
    den = mask.sum((1, 3))
    mean = (value * mask).sum((1, 3)) / den.clamp_min(1)
    keep = den > 0
    return (mean * keep).sum(1) / keep.sum(1).clamp_min(1)

def release_terms(logits, target, mask):
    """The v6 release objective, excluding every unobserved actor/hand."""
    y = target.to(logits)
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction='none')
    cls = .5 * (actor_mean(bce, mask*y) + actor_mean(bce, mask*(1-y)))
    pair = mask[:, 1:] * mask[:, :-1]
    change = (y[:, 1:] - y[:, :-1]).abs() * pair
    transition = F.pad(change, (0, 0, 0, 0, 1, 0))
    b, t, p, h = y.shape
    near = F.max_pool1d(transition.permute(0, 2, 3, 1).reshape(b*p*h, 1, t), 9, 1, 4)
    near = near.reshape(b, p, h, t).permute(0, 3, 1, 2)
    boundary = actor_mean(bce, near*mask)
    probability = logits.sigmoid()
    delta = (probability[:, 1:] - probability[:, :-1]) - (y[:, 1:] - y[:, :-1])
    transition_loss = actor_mean(delta.square(), change)
    stable = actor_mean((probability[:, 1:] - probability[:, :-1]).square(), pair*(1-change))
    den = mask.sum(1)
    occupancy = (((probability-y)*mask).sum(1) / den.clamp_min(1)).square()
    observed = den > 0
    occupancy = (occupancy*observed).sum((1, 2))/observed.sum((1, 2)).clamp_min(1)
    clock = torch.arange(t, device=y.device)[None, :, None, None]
    last = torch.where((y > .5) & (mask > .5), clock, -1).amax(1, keepdim=True)
    released = (clock > last) & (last >= 0) & (mask > .5)
    release = actor_mean(bce, released)
    return dict(release_class=cls, boundary=boundary, transition=transition_loss,
                release_stable=stable, occupancy=occupancy, release=release)

def _candidate(output, batch, swap=False):
    def target(key, person_axis):
        value = batch[key]
        return value.flip(person_axis) if swap else value
    y = target('contact_valid', 2)
    observed = target('actor_mask', 1)
    mask = batch['frame_valid'][:, :, None, None] * observed[:, None, :, None]
    mask = mask.expand_as(y)
    fixed = target('fixed_target', 1)
    active = target('fixed_valid', 1) * observed[:, :, None]
    weights = target('valid_pos_weight', 1)[:, None]
    local = batch['local_points']
    distance = (local[:, None, None] - fixed[:, :, :, None]).norm(dim=-1)
    soft = torch.exp(-distance.square() / (2*.05**2))
    point_bce = F.binary_cross_entropy_with_logits(output['pred_point_logits'], soft,
                   pos_weight=local.new_tensor(20.), reduction='none').mean(-1)
    point = (point_bce*active).sum((1, 2))/active.sum((1, 2)).clamp_min(1)
    error = ((output['fixed_local_point']-fixed).norm(dim=-1)-.02).clamp_min(0)
    position = F.smooth_l1_loss(error, torch.zeros_like(error), beta=.05, reduction='none')/.1
    position = (position*active).sum((1, 2))/active.sum((1, 2)).clamp_min(1)
    probability = (output['pred_point_logits']/.1).softmax(-1)
    cost = (distance-.02).clamp_min(0)
    cost = F.smooth_l1_loss(cost, torch.zeros_like(cost), beta=.05, reduction='none')/.1
    distribution = ((probability*cost).sum(-1)*active).sum((1, 2))/active.sum((1, 2)).clamp_min(1)
    pred = output['fixed_local_point'].flatten(1, 2)
    relations = batch['pair_target']
    pair_valid = batch['pair_valid']
    if swap:
        order = [2, 3, 0, 1]
        relations = relations[:, order][:, :, order]
        pair_valid = pair_valid[:, order][:, :, order]
    actor_hands = observed.repeat_interleave(2, -1)
    pair_valid = pair_valid*actor_hands[:, :, None]*actor_hands[:, None, :]
    # Directed pairs are symmetric; counting both has the same mean as six pairs.
    residual = ((pred[:, :, None]-pred[:, None, :]-relations).norm(dim=-1)-.02).clamp_min(0)
    relative = F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=.05, reduction='none')/.1
    relative = (relative*pair_valid).sum((1, 2))/pair_valid.sum((1, 2)).clamp_min(1)
    logits = output['pred_contact_logits']
    bce_all = F.binary_cross_entropy_with_logits(logits, y, pos_weight=weights, reduction='none')
    bce = actor_mean(bce_all, mask)
    same = (y[:, 1:] == y[:, :-1]) * mask[:, 1:] * mask[:, :-1]
    stable = actor_mean((logits.sigmoid()[:, 1:]-logits.sigmoid()[:, :-1]).abs(), same)
    release = release_terms(logits, y, mask)
    release_total = (release['release_class'] + .5*release['boundary'] + .25*release['transition']
          + .1*release['release_stable'] + .25*release['occupancy'] + .25*release['release'])
    total = point + position + relative + .25*distribution + .5*bce + .05*stable + .5*release_total
    return dict(total=total, point=point, position=position, relative_geometry=relative,
                distribution=distribution, bce=bce, stable=stable, release_total=release_total, **release)

def mixed_losses(output, batch):
    """Window assignment applies to CORE4D only; OMOMO slot is scheduled."""
    direct, flipped = _candidate(output, batch), _candidate(output, batch, True)
    swap = (batch['source'] == 0) & (flipped['total'].detach() < direct['total'].detach())
    selected = {key: torch.where(swap, flipped[key], direct[key]) for key in direct}
    return {key: value.mean() for key, value in selected.items()}, swap

def align(value, swaps):
    return torch.where(swaps.reshape(-1, *([1]*(value.ndim-1))), value.flip(2), value)
