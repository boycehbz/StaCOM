import torch

from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS

from utils.rotation_conversions import matrix_to_axis_angle, axis_angle_to_matrix, matrix_to_rotation_6d

def attenuate_legs(model, motion, factor, anchor=None):
    """Geodesically shrink local leg rotations towards a valid recorded pose."""
    rotations = model.rotations(motion)
    if anchor is None:
        anchor = torch.zeros(len(motion), dtype=torch.long, device=motion.device)
    origin = rotations[torch.arange(len(motion), device=motion.device), anchor][:, None, LEG_ROTATIONS]
    delta = matrix_to_axis_angle(origin.transpose(-1, -2)@rotations[:, :, LEG_ROTATIONS])
    factor = torch.as_tensor(factor, device=motion.device, dtype=motion.dtype)
    if factor.ndim == 1:
        factor = factor[:, None, None, None]
    altered = origin@axis_angle_to_matrix(delta*factor)
    result = motion.clone()
    for j, r in zip(LEG_ROTATIONS, altered.unbind(2)):
        result[..., 6*j:6*(j+1)] = matrix_to_rotation_6d(r)
    return result
