import torch

from mix.motion.pair.continuity import contact_envelope

ARM_JOINTS=(13,14,16,17,18,19,20,21)

def restore(motion,reference):
    if reference is None or reference.shape!=motion.shape:
        raise RuntimeError('Generated pre-contact motion reference is required')
    result=motion.clone()
    for j in ARM_JOINTS:result[...,j*6:(j+1)*6]=reference[...,j*6:(j+1)*6]
    return result

def gates(active,valid,arm_depth):
    """An object collision on one arm cannot activate the other free arm."""
    # Match whole-body approach/release timing. A twelve-frame arm ramp under
    # a twenty-four-frame torso recovery made shoulders rush to catch up.
    contact=contact_envelope(active>.5,valid,radius=24)
    avoidance=contact_envelope(arm_depth>.005,valid,radius=24)
    return torch.maximum(contact,avoidance)

def correction_curve(knots,length):
    """C1 cubic interpolation with zero endpoint correction velocity."""
    count=knots.shape[1]
    if count<2:raise ValueError('At least two correction knots required')
    t=torch.linspace(0,count-1,length,device=knots.device,dtype=knots.dtype)
    left=t.floor().long().clamp_max(count-2);u=(t-left)[None,:,None]
    tangent=torch.zeros_like(knots);tangent[:,1:-1]=(knots[:,2:]-knots[:,:-2])*.5
    a=knots[:,left];b=knots[:,left+1];ma=tangent[:,left];mb=tangent[:,left+1]
    return (2*u**3-3*u**2+1)*a+(u**3-2*u**2+u)*ma+(-2*u**3+3*u**2)*b+(u**3-u**2)*mb

def elbow_plane_deviation(rotation,correction):
    """Soft cost for leaving the generated elbow plane, without freezing it.

    A hard one-axis solve can make otherwise reachable contacts infeasible.
    The cost uses the model's local plane, not a fixed anatomical angle range.
    At an exactly straight reference the plane is undefined; use isotropic
    deviation instead of dividing by zero or allowing an unpenalized axis.
    """
    from utils.rotation_conversions import matrix_to_axis_angle
    value=matrix_to_axis_angle(rotation)
    axis=value/value.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    return correction-(correction*axis).sum(-1,keepdim=True)*axis
