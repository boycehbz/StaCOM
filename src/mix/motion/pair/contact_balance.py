import torch

def hand_weights(distance, active, bound=.10):
    """One constant weight per hand/window; no framewise target switching.

    Mean positive excess gives persistently failing hands more attention.
    Unnormalised weights lie in [1,2); active-hand mean is exactly one.
    No gradient through ranking, and no extra FK/SMPL evaluation.
    """
    mask = (active > .5).to(distance)
    count = mask.sum(1)
    usable = count > 0
    excess = ((distance.detach() - bound).clamp_min(0) * mask).sum(1) / count.clamp_min(1)
    score = 1 + excess / (excess + bound)
    normalizer = (score * usable).sum() / usable.sum().clamp_min(1)
    return torch.where(usable, score / normalizer.clamp_min(1e-8), torch.ones_like(score))[:, None]
