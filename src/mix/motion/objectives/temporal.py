import torch

import torch.nn.functional as F

from utils.rotation_conversions import matrix_to_axis_angle, axis_angle_to_matrix, matrix_to_rotation_6d

from mix.motion.gait.locomotion import world_points

WEIGHTS = dict(temporal_root_velocity=1., temporal_root_acceleration=.1,
               temporal_joint_velocity=1., temporal_joint_acceleration=.1,
               temporal_angular_velocity=.2, temporal_angular_acceleration=.01)

def derivatives(position, rotation, frame, fps):
    pair = frame[:, 1:] * frame[:, :-1]
    triple = pair[:, 1:] * frame[:, :-2]
    velocity = torch.diff(position, dim=1) * fps
    angular = matrix_to_axis_angle(rotation[:, 1:] @ rotation[:, :-1].transpose(-1, -2)) * fps
    return dict(velocity=velocity, acceleration=torch.diff(velocity, dim=1)*fps,
                angular_velocity=angular, angular_acceleration=torch.diff(angular, dim=1)*fps,
                pair=pair, triple=triple)

def sequence_mean(value, mask):
    while value.ndim > 2:
        value = value.mean(-1)
    return (value * mask).sum(1) / mask.sum(1).clamp_min(1)

def motion_derivatives(model, x, native, data):
    rotation = model.rotations(x)[:, :, :22]
    frame_rotation = data.get('motion_frame', data['obj_pose'])[..., :3, :3]
    rotation = torch.cat(((frame_rotation @ rotation[:, :, 0]).unsqueeze(2), rotation[:, :, 1:]), 2)
    return derivatives(world_points(native, data)[:, :, :22], rotation,
                       data['frame_valid'], model.motion_fps)

def correction_temporal_values(model, x, native, data):
    d = motion_derivatives(model, x, native, data)
    # Keep axes separate: horizontal motion must not hide new vertical spikes.
    return dict(root_acceleration=d['acceleration'][:, :, 0].abs(),
                joint_acceleration=d['acceleration'].norm(dim=-1),
                angular_acceleration=d['angular_acceleration'].norm(dim=-1),
                triple=d['triple'])

def temporal_safe(trial, reference):
    """Check the actual complete candidate, including both window boundaries."""
    mask = reference['triple']
    good = torch.ones(len(mask), dtype=torch.bool, device=mask.device)
    for key in ('root_acceleration', 'joint_acceleration', 'angular_acceleration'):
        a, b = trial[key], reference[key]
        if a.shape[1] == 0:
            continue
        valid = mask[..., None] > .5
        # 0.5%/roundoff budget is relative to the original, never accumulated.
        # A short neighbourhood allows a smooth correction to shift a peak by
        # one frame; a frame-by-frame ceiling would freeze almost every update.
        envelope = F.max_pool1d(b.transpose(1,2),5,stride=1,padding=2).transpose(1,2)
        limit = envelope.clamp_min(.1)*1.005 + .002
        good &= ((a <= limit) | ~valid).flatten(1).all(1)
        mean_a = (a*mask[..., None]).sum(1)/mask.sum(1).clamp_min(1)[:, None]
        mean_b = (b*mask[..., None]).sum(1)/mask.sum(1).clamp_min(1)[:, None]
        good &= (mean_a <= mean_b*1.005+.002).all(-1)
        good &= torch.isfinite(a).flatten(1).all(1)
    return good

def smooth_increment(value, frame):
    channels = value.flatten(2).transpose(1, 2)
    kernel = value.new_tensor([1., 2., 3., 2., 1.])[None, None]/9
    num = F.conv1d(F.pad(channels*frame[:, None], (2, 2), mode='replicate'),
                   kernel.expand(channels.shape[1], 1, 5), groups=channels.shape[1])
    den = F.conv1d(F.pad(frame[:, None], (2, 2), mode='replicate'), kernel).clamp_min(1e-6)
    return (num/den).transpose(1, 2).reshape_as(value)*frame.reshape(*frame.shape, *([1]*(value.ndim-2)))

def blend_correction(model, reference, candidate, weight):
    """Blend an entire correction curve on SO(3); preserve untouched channels."""
    base=model.rotations(reference);trial=model.rotations(candidate)
    delta=matrix_to_axis_angle(trial @ base.transpose(-1,-2))
    rotation=axis_angle_to_matrix(delta*weight[...,None]) @ base
    out=reference+weight*(candidate-reference)
    six=matrix_to_rotation_6d(rotation).flatten(-2)
    unchanged=(candidate[...,:312].reshape(*reference.shape[:2],52,6)
               ==reference[...,:312].reshape(*reference.shape[:2],52,6)).all(-1)
    out[...,:312]=torch.where(unchanged[...,None],reference[...,:312].reshape(*reference.shape[:2],52,6),six.reshape(*reference.shape[:2],52,6)).flatten(-2)
    return torch.where(weight==0,reference,torch.where(weight==1,candidate,out))

def dynamics_losses(model, x, gt, native, target_native, data, t):
    if not getattr(model, 'temporal_training_enabled', False):
        return {}
    p = motion_derivatives(model, x, native, data)
    g = motion_derivatives(model, gt.detach(), target_native.detach(), data)
    result = {}
    for kind, mask, beta in (('velocity', p['pair'], .25), ('acceleration', p['triple'], 2.)):
        for group in ('root', 'joint', 'angular'):
            if group == 'angular':
                a, b = p['angular_'+kind], g['angular_'+kind]
            elif group == 'root':
                a, b = p[kind][:, :, 0], g[kind][:, :, 0]
            else:
                # Relative articulation and root dynamics are supervised separately.
                a = p[kind][:, :, 1:]-p[kind][:, :, :1]
                b = g[kind][:, :, 1:]-g[kind][:, :, :1]
            error = F.smooth_l1_loss(a, b, beta=beta, reduction='none').mean(-1)
            if group=='angular' and data.get('_hand_fit_screened',False):
                from mix.motion.gait.hand_fit import wrist_target_mean
                error=wrist_target_mean(error,data,1 if kind=='velocity' else 2)
            key = 'temporal_'+group+'_'+kind
            result[key+'_loss'] = (sequence_mean(error, mask)*model.time_weight(t)).mean()*getattr(model, key+'_weight')
    return result
