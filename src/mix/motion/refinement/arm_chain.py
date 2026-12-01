import torch

import torch.nn.functional as F

def reach_shift(raw):
    """Separate bounded horizontal and vertical reach BEFORE foot planning."""
    xz=.4*torch.tanh(raw[...,:2])
    xz=xz*(.4/xz.norm(dim=-1,keepdim=True).clamp_min(.4))
    return torch.stack((xz[...,0],.25*torch.tanh(raw[...,2]),xz[...,1]),-1)

def chain_costs(native,rotations,reference_rotations,angles,valid):
    """Measure the actual FK arm, rather than wrist or local angle alone.

    Each actor and arm has its own temporal maximum. The pelvis-relative
    positions remove root translation but retain motion caused by torso and
    shoulder changes. Units for acceleration are m/s^2 at the pipeline's 30Hz.
    """
    from utils.rotation_conversions import matrix_to_axis_angle
    elbow=matrix_to_axis_angle(rotations[:,:,[7,8]])
    reference=matrix_to_axis_angle(reference_rotations[:,:,[18,19]])
    def principal(value):
        norm=value.norm(dim=-1,keepdim=True)
        return torch.where(norm>torch.pi,value*(1-2*torch.pi/norm.clamp_min(1e-8)),value)
    elbow=principal(elbow);reference=principal(reference)
    # A correction must not cheaply pass through straight and bend against
    # the model's reference. This is a soft direction cost, not a hard limit.
    axis=F.normalize(reference,dim=-1,eps=1e-6)
    reverse=F.relu(-(elbow*axis).sum(-1)).square()
    pair=valid[:,1:]*valid[:,:-1]
    triple=pair[:,1:]*pair[:,:-1]
    ids=[16,18,20,17,19,21]
    relative=native[:,:,ids]-native[:,:,:1]
    acceleration=torch.diff(relative,n=2,dim=1)*900
    acceleration=acceleration.reshape(*acceleration.shape[:2],2,3,3)
    energy=acceleration.square().sum(-1).mean(-1)*triple[...,None]
    # Penalty on the correction curve too, so posture compensation cannot
    # oscillate between shoulder, elbow and wrist while the palm stays fixed.
    changed=angles[:,:,[5,6,7,8,9,10]]
    dv=torch.diff(changed,dim=1)
    da=torch.diff(changed,n=2,dim=1)
    wrist=angles[:,:,[9,10]].square().sum(-1)
    return dict(
        acceleration=energy.sum()/triple.sum().clamp_min(1)/2,
        acceleration_peak=energy.amax(1).mean(),
        correction_velocity=(dv.square().sum(-1)*pair[...,None]).sum()/pair.sum().clamp_min(1)/6,
        correction_acceleration=(da.square().sum(-1)*triple[...,None]).sum()/triple.sum().clamp_min(1)/6,
        reverse=(reverse*valid[...,None]).sum()/valid.sum().clamp_min(1)/2,
        wrist=(wrist*valid[...,None]).sum()/valid.sum().clamp_min(1)/2)
