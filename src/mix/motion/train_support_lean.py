"""Two-epoch V56 continuation: learn balance during stable foot support."""
import sys

import torch
import torch.nn.functional as F

from mix.motion import feasible, train_backbone as base
from mix.motion.gait.locomotion import world_points

VERSION = 'v57_backbone_support_lean'
WATCH, schedule_key, validate, prepare_cache = base.WATCH, base.schedule_key, base.validate, base.prepare_cache
update = base.update


def average(x, mask):
    weight = mask.to(x).expand_as(x)
    axes = tuple(range(1, x.ndim))
    n = weight.sum(axes)
    per_actor = (x * weight).sum(axes) / n.clamp_min(1)
    return per_actor.sum() / (n > 0).sum().clamp_min(1)


def excess(x, margin, scale):
    v = (x.abs() - margin).clamp_min(0) / scale
    return F.smooth_l1_loss(v, torch.zeros_like(v), reduction='none')


def support_losses(world, markers, truth, agreement, valid):
    contact = agreement.bool() & valid.bool()[..., None]
    feet = torch.zeros_like(contact)
    feet[:, 1:-1] = contact[:, :-2] & contact[:, 1:-1] & contact[:, 2:]
    standing = feet.any(-1)
    weights = feet.to(world) / feet.sum(-1, keepdim=True).clamp_min(1)

    def incl(joints):
        support = (joints[:, :, [7, 8]] * weights[..., None]).sum(2)
        axis = joints[:, :, [0, 12]] - support[:, :, None]
        # Horizontal direction cosines keep the gradient bounded near vertical.
        return F.normalize(axis, dim=-1, eps=1e-5)[..., [0, 2]]

    error = incl(world) - incl(truth.detach())
    absolute = average(excess(error, .12, .15), standing[..., None, None])
    trend = world.sum() * 0
    lag = 4
    if world.shape[1] > lag:
        fixed = feet.unfold(1, lag + 1, 1)
        ok = (fixed == fixed[..., :1]).all(-1).all(-1) & standing[:, lag:]
        trend = average(excess(error[:, lag:] - error[:, :-lag], .09, .12), ok[..., None, None])
    # Marker order per foot: big toe, small toe, heel. Measure both axes
    # in 3D so toe-up and rolling onto an edge are treated symmetrically.
    a, b, h = markers.unbind(-2)
    n = F.normalize(torch.cross(a-h, b-h, dim=-1), dim=-1, eps=1e-6)
    sin_angle = n[..., [0, 2]].norm(dim=-1)
    plane = average(excess(sin_angle, .26, .20), feet)
    return dict(v57_support_lean_loss=3*absolute, v57_support_trend_loss=trend,
                v57_planted_plane_loss=1.5*plane)


def setup(output, epochs, contact_checkpoint):
    model, cfg, contact = base.setup(output, epochs, contact_checkpoint)
    old = feasible.training_losses

    def losses(model, state, data, target):
        out = old(model, state, data, target)
        out.update(support_losses(state['world'], state['foot_markers'],
                                  world_points(data['native_joints'], data),
                                  target['agreement'], data['frame_valid']))
        return out

    feasible.training_losses = losses
    cfg.training_stage = VERSION
    return model, cfg, contact


def training_manifest():
    return dict(base.training_manifest(), version=VERSION, parent='V56 swing global step 37472',
                v57_changes='training only: actor-specific stable support to pelvis/neck, four-frame trend, foot plane')


if __name__ == '__main__':
    from mix.motion.train import main
    main(backend=sys.modules[__name__])
