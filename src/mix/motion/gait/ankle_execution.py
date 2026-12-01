import torch

from mix.motion.gait import learned_gait as gait

IDS = (7, 8, 10, 11)

def masked_mean(value, valid):
    return (value * valid).sum() / valid.sum().clamp_min(1)

def teaching(rotation, teacher, valid):
    """All valid frames: local pose plus signed inter-frame rotation."""
    r = rotation[:, list(IDS)]
    gt = teacher[:, list(IDS)].detach()
    pose = masked_mean(gait.robust(r - gt, .25).mean((-1, -2, -3)), valid)
    velocity = pose * 0
    if len(r) > 1:
        actual = r[:-1].transpose(-1, -2) @ r[1:]
        target = gt[:-1].transpose(-1, -2) @ gt[1:]
        velocity = masked_mean(gait.robust(actual - target, .04).mean((-1, -2, -3)),
                               valid[:-1] * valid[1:])
    return pose, velocity

def correction_cost(rotation, reference, valid, pose_weight, acceleration_weight):
    """B,T score: stay near generated articulation, smooth added correction.

No speed penalty or phase mask: a fast unmodified swing costs exactly zero.
No GT at inference. Forefoot corrections cost twice as much as ankle ones.
Invalid frame boundaries are excluded from temporal differences.
"""
    r = rotation[:, :, list(IDS)]
    ref = reference[:, :, list(IDS)].detach()
    delta = r @ ref.transpose(-1, -2)
    identity = torch.eye(3, device=r.device, dtype=r.dtype)
    weights = r.new_tensor((1., 1., 2., 2.))
    residual = delta - identity
    pose = (residual.square().sum((-1, -2)) * weights).mean(-1) / 2
    result = pose_weight * pose * valid
    if r.shape[1] > 2:
        acceleration = delta[:, 2:] - 2 * delta[:, 1:-1] + delta[:, :-2]
        cost = (acceleration.square().sum((-1, -2)) * weights).mean(-1) / 2
        triple = valid[:, 2:] * valid[:, 1:-1] * valid[:, :-2]
        result = result.clone()
        result[:, 2:] = result[:, 2:] + acceleration_weight * cost * triple
    return result
