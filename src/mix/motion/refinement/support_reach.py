import torch

import torch.nn.functional as F

from utils.body import native_from_motion

from mix.motion.gait.locomotion import world_points

from mix.motion.gait.gait_cycle_stability import smooth_array

def correct(model,motion,data,targets):
    with torch.no_grad():
        _,native=native_from_motion(model,motion,vertices=False)
        w=world_points(native,data);hips=w[:,:,[1,2]].detach()
        length=((w[:,:,[4,5]]-hips).norm(dim=-1)+(w[:,:,[7,8]]-w[:,:,[4,5]]).norm(dim=-1)-.025).detach()
    with torch.enable_grad():
        value=torch.zeros(*motion.shape[:2],2,device=motion.device,requires_grad=True)
        optimizer=torch.optim.Adam([value],lr=.025)
        for _ in range(100):
            optimizer.zero_grad(set_to_none=True)
            delta=.18*torch.tanh(value)
            shift=torch.stack((delta[...,0],delta[...,0]*0,delta[...,1]),-1)
            excess=F.relu((hips+shift[:,:,None]-targets).norm(dim=-1)-length)
            loss=800*excess.square().mean()+delta.square().mean()+30*torch.diff(delta,n=2,dim=1).square().mean()
            loss.backward();optimizer.step()
    delta=(.18*torch.tanh(value)).detach()
    for b in range(len(delta)):
        n=int(data['frame_valid'][b].sum());delta[b,:n]=smooth_array(delta[b,:n],9)
    shift=torch.stack((delta[...,0],delta[...,0]*0,delta[...,1]),-1)
    result=motion.clone();result[...,322:325]+=torch.einsum('btji,btj->bti',data['motion_frame'][...,:3,:3],shift)
    return result,shift.norm(dim=-1).amax(1).tolist()
