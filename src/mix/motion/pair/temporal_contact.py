import math

import torch

import torch.nn.functional as F

from utils.rotation_conversions import rotation_6d_to_matrix, matrix_to_rotation_6d

def _segments(valid):
    for b in range(len(valid)):
        edges=torch.diff(F.pad(valid[b].bool().to(torch.int8),(1,1)))
        for a,z in zip((edges==1).nonzero().flatten().tolist(),(edges==-1).nonzero().flatten().tolist()):
            yield b,a,z

def _filter(value, valid, sigma, radius):
    result=value.clone()
    offsets=torch.arange(-radius,radius+1,device=value.device,dtype=value.dtype)
    kernel=torch.exp(-.5*(offsets/sigma).square());kernel/=kernel.sum()
    for b,a,z in _segments(valid):
        if z-a<3:continue
        source=value[b,a:z];length=z-a
        flat=source.reshape(length,-1).T[:,None,:]
        smooth=F.conv1d(F.pad(flat,(radius,radius),mode='replicate'),kernel[None,None])
        smooth=smooth[:,0].T.reshape_as(source)
        t=torch.linspace(0,1,length,device=value.device,dtype=value.dtype).reshape((length,)+(1,)*(source.ndim-1))
        result[b,a:z]=smooth+(1-t)*(source[0]-smooth[0])+t*(source[-1]-smooth[-1])
    return result

@torch.no_grad()
def smooth_motion(model, motion, data, sigma_frames=1.0):
    """Filter SO(3) rotations; cap root changes to 3cm and keep endpoints.

    No contact mask, object, shape or event plan is edited. Caller must
    decode auxiliary joints and re-fit contacts afterwards.
    """
    sigma=float(sigma_frames)
    if not math.isfinite(sigma) or not 0 < sigma <= 2:
        raise ValueError('Smoothing sigma must be in (0, 2] frames')
    radius=max(1,math.ceil(3*sigma));valid=data['frame_valid'].bool()
    result=motion.clone()
    rotations=rotation_6d_to_matrix(motion[...,:312].reshape(-1,6)).reshape(*motion.shape[:2],52,3,3)
    target=_filter(rotations,valid,sigma,radius)
    u,_,vh=torch.linalg.svd(target)
    sign=torch.ones_like(target[...,0]);sign[...,-1]=torch.linalg.det(u@vh)
    projected=(u*sign[...,None,:])@vh
    six=matrix_to_rotation_6d(projected).reshape(*motion.shape[:2],312)
    result[...,:312]=torch.where(valid[...,None],six,motion[...,:312])
    root=motion[...,322:325];delta=_filter(root,valid,sigma,radius)-root
    for b,a,z in _segments(valid):
        delta[b,a:z]*=(.03/delta[b,a:z].norm(dim=-1).amax().clamp_min(.03))
        result[b,a,:312]=motion[b,a,:312];result[b,z-1,:312]=motion[b,z-1,:312]
    result[...,322:325]=root+delta
    model.last_temporal_smoothing=dict(enabled=True,sigma_frames=sigma,kernel_radius_frames=radius,
        rotation_filter='matrix_gaussian_projected_SO3',root_max_shift_m=float(delta.norm(dim=-1).max()),
        segment_endpoints_preserved=True,inputs='decoded_pose_and_root_translation',before_contact_solver=True,
        object_trajectory_modified=False,contact_labels_modified=False)
    return result
