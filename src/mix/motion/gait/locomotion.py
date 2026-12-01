import math

import torch

import torch.nn.functional as F

LOSS_NAMES = ('foot_slide', 'foot_support', 'locomotion_root_velocity',
              'root_acceleration', 'root_trajectory')

def init_locomotion(model, config):
    model.locomotion_enabled = bool(getattr(config, 'locomotion_enabled', False))
    model.locomotion_loss_names = LOSS_NAMES if model.locomotion_enabled else ()
    for name, default in (('motion_fps',30.), ('support_height_m',.04),
                          ('support_speed_mps',.15)):
        value=float(getattr(config,name,default))
        if not math.isfinite(value) or value<=0:raise ValueError(name)
        setattr(model,name,value)
    for name, default in zip(LOSS_NAMES,(2.,10.,2.,.05,10.)):
        value=float(getattr(config,name+'_weight',default))
        if not math.isfinite(value) or value<0:raise ValueError(name)
        setattr(model,name+'_weight',value)
    if getattr(model, 'round9_enabled', False):
        model.locomotion_loss_names=tuple(n for n in model.locomotion_loss_names
                                         if n not in ('foot_slide', 'foot_support'))

def world_points(native, data):
    pose=data.get('motion_frame', data['obj_pose'])
    return torch.einsum('btij,btvj->btvi',pose[...,:3,:3],native)+pose[...,None,:3,3]

def support_pairs(feet, frame, fps=30., height=.04, speed=.15, floor=0.):
    """B,T-1,6 masks for the same stationary surface point in both frames."""
    with torch.no_grad():
        floor=torch.as_tensor(floor,device=feet.device,dtype=feet.dtype)
        if floor.ndim==1:floor=floor[:,None]
        floor=torch.broadcast_to(floor,feet.shape[:2])
        near=(feet[...,1]-floor[...,None]).abs()<=height
        velocity=(feet[:,1:]-feet[:,:-1])*fps
        quiet=(velocity[...,[0,2]].norm(dim=-1)<=speed)&(velocity[...,1].abs()<=speed)
        pair=(frame[:,1:]*frame[:,:-1])>.5
        return near[:,1:]&near[:,:-1]&quiet&pair[...,None]

def locomotion_losses(model, x, gt, data, t, native=None, target_native=None):
    if not model.locomotion_enabled:return {}
    from utils.body import native_from_motion
    if native is None:
        shape=model.pose_dim
        fixed=torch.cat((x[...,:shape],x[...,shape:shape+10].detach(),x[...,shape+10:]),-1)
        _,native=native_from_motion(model,fixed,vertices=False)
    if target_native is None:
        with torch.no_grad():_,target_native=native_from_motion(model,gt,vertices=False)
    pred=world_points(native,data)
    target=world_points(target_native.detach(),data)
    result = world_locomotion_losses(model,pred,target,data,t)
    if getattr(model, 'swing_enabled', False):
        from mix.motion.gait.swing import losses as swing_losses
        result.update(swing_losses(model, x, data, t, target_native))
    return result

def world_locomotion_losses(model, pred, target, data, t):
    frame=data['frame_valid'].to(pred);fps=model.motion_fps
    # SMPL-X native55 + five face vertex joints + six toe/heel vertex joints.
    feet=pred[:,:,60:66];gt_feet=target[:,:,60:66]
    if not getattr(model, 'round9_enabled', False):
        support=support_pairs(gt_feet,frame,fps,model.support_height_m,
                              model.support_speed_mps,data.get('ground_height',model.ground_height)).to(pred)
    def reduce(value,mask):
        weight=model.time_weight(t).reshape(len(pred),*([1]*(value.ndim-1)))
        return (value*mask*weight).sum()/mask.sum().clamp_min(1.)
    pair=frame[:,1:]*frame[:,:-1]
    triple=pair[:,1:]*frame[:,:-2]
    root=pred[:,:,0];gt_root=target[:,:,0]
    velocity=(root[:,1:]-root[:,:-1])*fps
    gt_velocity=(gt_root[:,1:]-gt_root[:,:-1])*fps
    foot_velocity=(feet[:,1:]-feet[:,:-1])*fps
    first=(frame>.5).long().argmax(1);batch=torch.arange(len(root),device=root.device)
    path=root-root[batch,first,None];gt_path=gt_root-gt_root[batch,first,None]
    huber=lambda a,b,delta:F.smooth_l1_loss(a,b,beta=delta,reduction='none').mean(-1)
    # Gate with GT support, never with predicted foot height (which could cheat
    # by lifting a sliding foot). Ground contact may include toe/heel rolls.
    values={
        'locomotion_root_velocity':reduce(huber(velocity,gt_velocity,.25),pair),
        'root_acceleration':reduce(huber((velocity[:,1:]-velocity[:,:-1])*fps,
                                         (gt_velocity[:,1:]-gt_velocity[:,:-1])*fps,2.),triple),
        'root_trajectory':reduce(huber(path,gt_path,.05),frame),
    }
    if not getattr(model, 'round9_enabled', False):
        values.update(foot_slide=reduce(huber(foot_velocity[...,[0,2]],torch.zeros_like(foot_velocity[...,[0,2]]),.1),support),
                      foot_support=reduce(huber(feet[:,1:],gt_feet[:,1:],.02),support))
    return {key+'_loss':value*getattr(model,key+'_weight') for key,value in values.items()}
