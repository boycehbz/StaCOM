import torch

from utils.body import native_from_motion

from utils.distance import collision_values

from mix.motion.gait.gait_cycle_stability import smooth_array

def correction(model,motion,data):
    with torch.no_grad():
        vertices,native= native_from_motion(model,motion)
        dominant=model.smpl.model.lbs_weights.argmax(-1)
        ids=torch.where(torch.isin(dominant,torch.tensor([0,1,2,4,5,7,8,10,11],device=motion.device)))[0][::3]
        vertices=vertices[:,:,ids].detach()
        before,_=collision_values(vertices,data)
        if getattr(model,'upper_body_v21_enabled',False):
            shoulder=native[:,:,[16,17]].detach()
            length=((native[:,:,[18,19]]-shoulder).norm(dim=-1)+
                    (native[:,:,[20,21]]-native[:,:,[18,19]]).norm(dim=-1)+.04).detach()
            target=data['contact_points'].reshape(*motion.shape[:2],2,3)
            active=data['contact_valid'].reshape(*motion.shape[:2],2)*data['frame_valid'][...,None]
    if float(before.max())<.02:return motion.new_zeros(*motion.shape[:2],3),dict(enabled=False)
    with torch.enable_grad():
        raw=torch.zeros(*motion.shape[:2],2,device=motion.device,requires_grad=True)
        opt=torch.optim.Adam([raw],lr=.035)
        for _ in range(140):
            opt.zero_grad(set_to_none=True)
            xz=.25*torch.tanh(raw)
            xz=xz*(.25/xz.norm(dim=-1,keepdim=True).clamp_min(.25))
            shift=torch.stack((xz[...,0],xz[...,0]*0,xz[...,1]),-1)
            depth,_=collision_values(vertices+shift[:,:,None],data,tolerance=.001)
            loss=5000*(depth.square().mean()+depth.amax(-1).square().mean())+2*xz.square().mean()+40*torch.diff(xz,n=2,dim=1).square().mean()
            if getattr(model,'upper_body_v21_enabled',False):
                excess=torch.relu((shoulder+shift[:,:,None]-target).norm(dim=-1)-length)
                reach=(excess.square()*active).sum(1)/active.sum(1).clamp_min(1)
                loss=loss+5000*(reach.mean()+reach.max())
            loss.backward();opt.step()
    xz=(.25*torch.tanh(raw)).detach()
    xz=xz*(.25/xz.norm(dim=-1,keepdim=True).clamp_min(.25))
    for b in range(len(xz)):
        n=int(data['frame_valid'][b].sum());xz[b,:n]=smooth_array(xz[b,:n],15)
    xz=xz*(.25/xz.norm(dim=-1,keepdim=True).clamp_min(.25))
    shift=torch.stack((xz[...,0],xz[...,0]*0,xz[...,1]),-1)
    with torch.no_grad():after,_=collision_values(vertices+shift[:,:,None],data)
    return shift,dict(enabled=True,max_shift_m_by_actor=shift.norm(dim=-1).amax(1).tolist(),
        lower_body_grid_depth_before_m=float(before.max()),translated_proposal_grid_depth_m=float(after.max()),
        must_rebuild_support=True)
