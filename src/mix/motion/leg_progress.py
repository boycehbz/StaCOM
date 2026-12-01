import torch

from torch.nn import functional as F

def masked_cost(error, mask, scale):
    robust = F.smooth_l1_loss(error / scale, torch.zeros_like(error), reduction='none').mean(-1)
    return (robust * mask).sum() / mask.sum().clamp_min(1)

def progress_loss(pred, truth, stance, valid):
    # Each foot in world coordinates. Record natural weight transfer rather than
    # forcing the root and both feet to move together during single support.
    foot = pred[:, :, [7, 8]][..., [0, 2]]
    target = truth[:, :, [7, 8]][..., [0, 2]]
    rel = foot - pred[:, :, :1][..., [0, 2]]
    target_rel = target - truth[:, :, :1][..., [0, 2]]
    loss = pred.new_zeros(())
    lags = [lag for lag in (3, 8, 15) if lag < valid.shape[1]]
    for lag in lags:
        mask = valid.unfold(1, lag+1, 1).all(-1)[..., None]
        planted = stance.unfold(1,lag+1,1).all(-1)
        delta = foot[:, lag:] - foot[:, :-lag]
        stride = target[:, lag:] - target[:, :-lag]
        rel_delta = rel[:, lag:] - rel[:, :-lag]
        target_delta = target_rel[:, lag:] - target_rel[:, :-lag]
        # True displacements preserve rolling/pivoting of a planted foot.
        loss += masked_cost(delta-stride, mask & planted, .06)
        loss += masked_cost(rel_delta-target_delta, mask & ~planted, .10)
    return loss/max(1,len(lags))

def rollout_losses(model, motion, state, data):
    from mix.motion.gait.locomotion import world_points
    from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS

    valid = data['frame_valid'].bool()
    truth = world_points(data['native_joints'], data).detach()
    stride = progress_loss(state['world'], truth, data['v2_teacher_stance'].bool(), valid)
    ids = list(LEG_ROTATIONS)
    if torch.is_grad_enabled() and stride.requires_grad:
        # Route this auxiliary gradient through leg pose channels only. The
        # existing contact, placement and support losses still train the root.
        (grad,) = torch.autograd.grad(stride, motion, retain_graph=True)
        dims = (*motion.shape[:2],52,6)
        delta = (motion-motion.detach())[...,:312].reshape(dims)[:,:,ids]
        stride = stride.detach()+(grad[...,:312].reshape(dims)[:,:,ids].detach()*delta).sum()
    pose = motion[...,:312].reshape(*motion.shape[:2],52,6)[:,:,ids]
    target = model._encode_motion(data).detach()[...,:312].reshape(*motion.shape[:2],52,6)[:,:,ids]
    return dict(v61_root_foot_progress_loss=stride, v61_leg_pose_loss=.15*masked_cost(
        pose-target, valid[...,None].expand_as(pose[...,0]), .25))
