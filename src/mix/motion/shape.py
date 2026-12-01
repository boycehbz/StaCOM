import torch

from torch.nn import functional as F

def identity(target, valid):
    if target.ndim == 4 and target.shape[-2] == 1:
        target = target.squeeze(-2)
    if target.shape != (*valid.shape, 10):
        raise ValueError('Expected actor/time/10 shape identity')
    weight = valid.to(target)[..., None]
    return ((target.detach()*weight).sum(1, keepdim=True)
            / weight.sum(1, keepdim=True).clamp_min(1)).expand_as(target)

def shape_identity_loss(motion, target, valid):
    shape = motion[..., 312:322]
    target = identity(target, valid)
    error = F.smooth_l1_loss(shape/.5, target/.5, beta=1., reduction='none').mean(-1)
    # Reduce per actor before pooling; neither actor's signed error cancels.
    counts = valid.sum(1)
    actor_error = (error*valid).sum(1)/counts.clamp_min(1)
    return 10.*(actor_error*(counts > 0)).sum()/(counts > 0).sum().clamp_min(1)

def neutralize_shape(motion):
    return torch.cat((motion[..., :312], torch.zeros_like(motion[..., 312:322]),
                      motion[..., 322:]), -1)

def apply_identity(motion, data):
    shape = data.get('mix_shape_identity_v48')
    if shape is None:
        return neutralize_shape(motion)
    return torch.cat((motion[..., :312], identity(shape, data['frame_valid']),
                      motion[..., 322:]), -1)

def endpoint_velocity(model, x, velocity, time, shape):
    """Replace only beta's clean endpoint; leave the noisy bridge consistent."""
    target = (shape-model.global_mean[312:322])/model.global_std[312:322]
    return torch.cat((velocity[..., :312],
        (x[..., 312:322]-target)/time[:, None, None], velocity[..., 322:]), -1)

def predict_velocity(model, x, data, time):
    from model.planner import StructuredDoubleMotionModel
    from mix.motion.pair.coupled_generation import proposed_root, velocity
    # Call the same base Flow network twice as V23, but supply identity BEFORE
    # both shape-dependent pelvis calculations. No post-hoc root correction.
    base = super(StructuredDoubleMotionModel, model)._predict_velocity
    if getattr(model, 'repair_v49_condition_clock', False):
        from mix.motion.repair import predict_velocity as repair_velocity
        base = lambda x, data, time: repair_velocity(model, x, data, time)
    if getattr(model, 'shared_plan_v50_enabled', False):
        from mix.motion.shared_plan import predict_velocity as shared_velocity
        base = lambda x, data, time: shared_velocity(model, x, data, time)
    shape = data.get('mix_shape_identity_v48')
    if shape is None:
        shape = x.new_zeros(*x.shape[:2], 10)
    shape = identity(shape, data['frame_valid'])
    original = base(x, data, time)
    if model.coupled_generation_v23_enabled:
        conditioned = endpoint_velocity(model, x, original, time, shape)
        model._v23_shared_root_override = proposed_root(model, x, data, time, conditioned)
        try:
            original = base(x, data, time)
            raw = x-time[:, None, None]*original
            model.last_shape_prediction_v48 = raw*model.global_std+model.global_mean
            conditioned = endpoint_velocity(model, x, original, time, shape)
            return velocity(model, x, data, time, conditioned)
        finally:
            model._v23_shared_root_override = None
    raw = x-time[:, None, None]*original
    model.last_shape_prediction_v48 = raw*model.global_std+model.global_mean
    return endpoint_velocity(model, x, original, time, shape)
