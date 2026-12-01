import torch

import torch.nn.functional as F

from mix.motion.pair import planner
from utils import foot_geometry as foot_pose
from mix.motion.objectives import feasibility as feasibility_objectives

from mix.motion.pair.ground_contact import losses as ground_losses

from utils.body import native_from_motion

from mix.motion.gait.locomotion import world_points

from mix.motion.objectives.repair_losses import huber

def body_losses(model,motion,raw,data,teacher):
    valid=data['frame_valid']
    fixed=torch.cat((motion[...,:312],motion[...,312:322].detach(),motion[...,322:]),-1)
    native=native_from_motion(model,fixed,vertices=False)[1]
    world=world_points(native,data)
    truth=world_points(data['native_joints'].detach(),data)
    physical=dict(data,_gt_plan_teacher=dict(teacher_motion=teacher.detach(),
        geometric_reliability_mask=valid[...,None].expand(-1,-1,2)))
    out=feasibility_objectives.losses(model,motion,native,physical)
    out.update(foot_pose.losses(raw,teacher,valid,model.foot_pose_center,model.foot_pose_radius,model.foot_pose_weights))
    out.update(ground_losses(model,fixed,data))
    out.update(model.pair_losses(native,data))
    out['v10_native_joint_loss']=model.joint_loss_weight*feasibility_objectives.balanced(
        F.smooth_l1_loss(world[:,:,:22],truth[:,:,:22],beta=.05,reduction='none').mean((-1,-2)),valid)
    if getattr(model, 'raw_constraints_v22_enabled', False):
        from mix.motion.objectives.raw_constraints import losses as raw_losses
        out.update(raw_losses(model,raw,data))
    else:
        out['v10_contact_loss']=model.contact_loss_weight*model._contact_loss(motion,data,motion.new_zeros(len(motion)))
    out['v10_object_loss']=model._object_penetration_loss(motion,data,motion.new_zeros(len(motion)))
    if motion.shape[1]>2:
        triple=valid[:,2:]*valid[:,1:-1]*valid[:,:-2]
        relative=world[:,:,:22]-world[:,:,:1];target=truth[:,:,:22]-truth[:,:,:1]
        acceleration=torch.diff(relative-target,n=2,dim=1)*model.motion_fps**2
        out['v10_temporal_loss']=.5*feasibility_objectives.balanced(huber(acceleration/5.,1.).mean((-1,-2)),triple)
    return out

def forward(model,data,return_motion=False):
    if getattr(model,'raw_constraints_v22_enabled',False):
        from mix.motion.pair.training import aligned_training_data
        data=aligned_training_data(data)
    target=model._encode_motion(data).detach()
    x0=(target-model.global_mean)/model.global_std
    b,t=data['frame_valid'].shape
    time=torch.rand(b,device=x0.device)
    noise=torch.randn_like(x0);bridge=(1-(1-model.sigma_min)*time[:,None,None])*x0+time[:,None,None]*noise
    velocity=model._predict_velocity(bridge,data,time)
    desired=noise-(1-model.sigma_min)*x0
    motion=model._decode_motion(bridge-time[:,None,None]*velocity,frame_valid=data['frame_valid'])
    raw=model.last_raw_foot_motion
    valid=data['frame_valid'][...,None]
    flow=((velocity-desired).square()*valid).sum()/(valid.sum()*velocity.shape[-1]).clamp_min(1)
    losses={'flow_loss':model.flow_loss_weight*flow}
    losses['pose_l1_loss']=model.l1_loss_weight*((motion[...,:325]-target[...,:325]).abs()*valid).sum()/(valid.sum()*325).clamp_min(1)
    losses.update({'planner_'+k:v for k,v in planner.losses(model,data).items()})
    losses.update(body_losses(model,motion,raw,data,target))
    return (losses,motion,raw) if return_motion else losses

def rollout(model,data,steps=8,return_motion=False):
    b,t=data['frame_valid'].shape
    x=torch.randn(b,t,model.input_feats,device=data['frame_valid'].device)
    # Last-step gradient with recurrent modules left in training mode.
    with torch.no_grad():
        for i in range(steps-1):x-=model._predict_velocity(x,data,x.new_full((b,),1-i/steps))/steps
    motion=model._decode_motion(x-model._predict_velocity(x,data,x.new_full((b,),1/steps))/steps,frame_valid=data['frame_valid'])
    losses=body_losses(model,motion,model.last_raw_foot_motion,data,model._encode_motion(data))
    return (losses,motion,model.last_raw_foot_motion) if return_motion else losses
