import torch

import torch.nn.functional as F

def actor_mean(value, mask):
    mask = torch.broadcast_to(mask, value.shape).to(value)
    den = mask.sum((1, 3))
    result = (value * mask).sum((1, 3)) / den.clamp_min(1)
    keep = den > 0
    return (result * keep).sum() / keep.sum().clamp_min(1)

def loss(logits, target, valid):
    """Equal active/inactive and actor weighting, plus real transitions.
    No imposed window-end release; persistent contacts retain positive labels.
    """
    mask = valid[:, :, None, None].to(logits)
    y = target.to(logits)
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction='none')
    cls = .5 * (actor_mean(bce, mask*y) + actor_mean(bce, mask*(1-y)))
    pair = mask[:, 1:] * mask[:, :-1]
    change = (y[:, 1:] - y[:, :-1]).abs() * pair
    transition = F.pad(change, (0, 0, 0, 0, 1, 0))
    near = F.max_pool1d(transition.permute(0, 2, 3, 1).flatten(0, 2)[:, None], 9, 1, 4)
    near = near[:, 0].reshape(len(y), 2, 2, y.shape[1]).permute(0, 3, 1, 2)
    boundary = actor_mean(bce, near*mask)
    p = logits.sigmoid()
    delta = (p[:, 1:] - p[:, :-1]) - (y[:, 1:] - y[:, :-1])
    transition_loss = actor_mean(delta.square(), change)
    stable = actor_mean((p[:, 1:] - p[:, :-1]).square(), pair*(1-change))
    den = mask.sum(1).clamp_min(1)
    occupancy = (((p-y)*mask).sum(1)/den).square().mean()
    clock=torch.arange(y.shape[1],device=y.device)[None,:,None,None]
    last=torch.where((y>.5)&(mask>.5),clock,-1).amax(1,keepdim=True)
    released=(clock>last)&(last>=0)&(mask>.5)
    # Only an actually observed release after real contact creates this label.
    # The persistent partner and right padding cannot become negative targets.
    release=actor_mean(bce,released)
    return cls + .5*boundary + .25*transition_loss + .1*stable + .25*occupancy + .25*release
