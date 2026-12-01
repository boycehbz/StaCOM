import torch

from torch import nn

from torch.nn import functional as F

VERSION = 'double_shared_root_temporal_endpoint_v23'

def install(model):
    if hasattr(model,'root_residual_v23'):return
    model.root_residual_v23=nn.Linear(256,3).to(next(model.parameters()).device)
    nn.init.zeros_(model.root_residual_v23.weight)
    nn.init.zeros_(model.root_residual_v23.bias)

def temporal_endpoint(value, valid, stride=4):
    """Fit overlapping triangular control values, interpolate with C1 bases.

Operate independently on each contiguous valid prefix. The endpoints are
included; no padding samples enter controls. Linear trajectories are retained
to within the boundary averaging bias. Nothing freezes a limb or root.
"""
    result=[]
    for p in range(len(value)):
        n=int(valid[p].sum())
        if n < 2:
            result.append(value[p]);continue
        if not torch.equal(valid[p].bool(),torch.arange(len(valid[p]),device=valid.device)<n):
            raise ValueError('V23 requires contiguous valid frames')
        clock=torch.arange(n,device=value.device,dtype=value.dtype)
        nodes=torch.arange(0,n,stride,device=value.device,dtype=value.dtype)
        if nodes[-1]!=n-1:nodes=torch.cat((nodes,nodes.new_tensor([n-1])))
        weights=(1-(clock[None]-nodes[:,None]).abs()/stride).clamp_min(0)
        weights=weights/weights.sum(-1,keepdim=True)
        controls=weights@value[p,:n]
        # Catmull-Rom/Hermite tangents: C1 continuity and no framewise switching.
        slopes=(controls[1:]-controls[:-1])/(nodes[1:]-nodes[:-1])[:,None]
        tangent=torch.cat((slopes[:1],(slopes[:-1]+slopes[1:])*.5,slopes[-1:]),0)
        right=torch.searchsorted(nodes,clock,right=True).clamp(1,len(nodes)-1)
        left=right-1;h=nodes[right]-nodes[left];u=((clock-nodes[left])/h)[:,None]
        smooth=(2*u**3-3*u**2+1)*controls[left]+(u**3-2*u**2+u)*h[:,None]*tangent[left]
        smooth+=(-2*u**3+3*u**2)*controls[right]+(u**3-u**2)*h[:,None]*tangent[right]
        result.append(torch.cat((smooth,value[p,n:]),0))
    return torch.stack(result)

def enable(model,cfg):
    from mix.motion.pair.training import enable as base
    base(model,cfg)
    cfg.coupled_generation_v23_enabled=True
    cfg.coupled_generation_v23_stride=4
    cfg.training_stage=VERSION
    cfg.raw22_training_contact_policy='v23_gt_supervised_and_original_pred_rollout_no_absolute_gt_attraction'
    model.coupled_generation_v23_enabled=True
    model.coupled_generation_v23_stride=4
    install(model)

def endpoint_for(model,value,valid):
    from mix.motion.pair.efficiency import enabled,temporal_endpoint as efficient_endpoint
    function=efficient_endpoint if enabled(model) else temporal_endpoint
    return function(value,valid,model.coupled_generation_v23_stride)

def shared_root(model,position,hidden,valid,moving_logits=None):
    override=getattr(model,'_v23_shared_root_override',None)
    if override is not None:
        if getattr(model,'constraint_completion_v35_enabled',False):
            if moving_logits is None:raise ValueError('V35 shared root requires predicted moving logits')
            from model.planner import gated_root_position
            # Gate the final shared trajectory, before both feet and body use
            # it. Keep Flow height and the V23/V34 root gradient path intact.
            from mix.motion.objectives.constraint_completion import movement_gate
            return gated_root_position(override,movement_gate(moving_logits),valid)
        return override
    correction=.10*torch.tanh(model.root_residual_v23(hidden))
    position=endpoint_for(model,position+correction,valid)
    model.last_v23_root_residual=correction
    return position

def proposed_root(model,x,data,time,old_velocity):
    endpoint=x-time[:,None,None]*old_velocity
    valid=data['frame_valid'].to(x)
    shape=endpoint[...,312:322]*model.global_std[312:322]+model.global_mean[312:322]
    shape=(shape*valid[...,None]).sum(1,keepdim=True)/valid.sum(1)[:,None,None].clamp_min(1)
    local=endpoint[...,322:325]*model.global_std[322:325]+model.global_mean[322:325]+pelvis_offset(model,shape)
    frame=data['motion_frame']
    root=torch.einsum('btij,btj->bti',frame[...,:3,:3],local)+frame[...,:3,3]
    # The first Flow pass supplies the complete height and placement estimate.
    # The second pass plans feet and poses against this same continuous root.
    # A learned bounded correction can adjust placement without forcing the
    # under-trained coarse planner's height onto the generated body.
    root = root + model.last_v23_root_residual
    if hasattr(model, 'relative_stance'):
        from mix.motion.relative_stance import stance_features
        features, basis = stance_features(root, data)
        # The endpoint variant retains the learned shift at the clean end.
        scale = 1 - time if getattr(model, 'relative_stance_endpoint', False) else 2 * time * (1 - time)
        scale = scale[:, None, None]
        root = root + scale * model.relative_stance(features, basis) * valid[..., None]
    return endpoint_for(model,root,valid)

def pelvis_offset(model,shape):
    body=model.smpl.model
    regressor=body.J_regressor[0]
    rest=torch.einsum('v,vc->c',regressor,body.v_template)
    basis=torch.einsum('v,vck->ck',regressor,body.shapedirs[...,:10])
    return rest+torch.einsum('...k,ck->...c',shape,basis)

def velocity(model,x,data,time,old_velocity):
    """One clean endpoint defines root, body and subsequent integration."""
    if (time<=0).any():raise ValueError('V23 velocity requires positive flow time')
    tau=time[:,None,None]
    endpoint=x-tau*old_velocity
    valid=data['frame_valid'].to(endpoint)
    body=endpoint_for(model,endpoint[...,:132],valid)
    # Native pelvis = translation + shape-dependent rest pelvis. This offset
    # must be removed; copying world pelvis into SMPL transl shifts every body.
    decoded_shape=endpoint[...,312:322]*model.global_std[312:322]+model.global_mean[312:322]
    shape=(decoded_shape*valid[...,None]).sum(1,keepdim=True)/valid.sum(1)[:,None,None].clamp_min(1)
    frame=data['motion_frame'];plan=model.last_motion_plan['position']
    root_local=torch.einsum('btji,btj->bti',frame[...,:3,:3],plan-frame[...,:3,3])
    translation=(root_local-pelvis_offset(model,shape)-model.global_mean[322:325])/model.global_std[322:325]
    endpoint=torch.cat((body,endpoint[...,132:322],translation,endpoint[...,325:]),-1)
    model.last_v23_endpoint=endpoint
    return (x-endpoint)/tau

def gt_condition(data):
    return dict(data,**{'conditioning_contact_'+k:data['contact_'+k] for k in ('points','normals','valid')},_raw22_conditions_aligned=True)

def multiscale_dynamics(pred,reference,valid,scale=.02):
    from mix.motion.objectives.raw_constraints import reduce_channels,robust
    losses=[]
    for lag in (1,2,4,8):
        if pred.shape[1]<=2*lag:continue
        mask=valid[:,:-2*lag]*valid[:,lag:-lag]*valid[:,2*lag:]
        a=pred[:,2*lag:]-2*pred[:,lag:-lag]+pred[:,:-2*lag]
        b=reference[:,2*lag:]-2*reference[:,lag:-lag]+reference[:,:-2*lag]
        # Keep legitimate moving accelerations; suppress excess, not motion.
        error=F.relu(a.norm(dim=-1)-b.detach().norm(dim=-1)-scale*.25)
        losses.append(reduce_channels(robust(error/(scale*lag)),mask))
    return torch.stack(losses).mean() if losses else pred.sum()*0

def pred_losses(model,motion,data):
    """Original Pred conditions, with no competing recorded root/hand goal.

GT supplies rotation priors and dynamic magnitude envelopes only. Actual Pred
contacts, ground, object and two bodies supply geometric goals.
"""
    from mix.motion.objectives.raw_constraints import native_raw,contact_losses,reduce_channels,robust
    from mix.motion.pair.coordination import root_reach
    from utils.foot_geometry import raw_rotations
    from mix.motion.objectives.posture_constraints import pair_depth
    from mix.motion.pair.ground_contact import sole_heights,penetration_loss
    from mix.motion.objectives.body_self_collision import scoped_body_self_collision
    from mix.motion.gait.locomotion import world_points
    from mix.motion.objectives.posture import envelope_values
    from mix.motion.objectives.feasibility import support_values
    valid=data['frame_valid'];native=native_raw(model,motion);world=world_points(native,data)
    truth=world_points(data['native_joints'].detach(),data)
    condition=dict(data,**{'contact_'+k:data.get('conditioning_contact_'+k,data['contact_'+k]) for k in ('points','normals','valid')})
    target=world_points(condition['contact_points'].squeeze(2),data)
    active=condition['contact_valid'].reshape(*valid.shape,2)*valid[...,None]
    contact=contact_losses(model,motion,condition)
    losses={'v10_contact_loss':4*contact['contact'],'raw23_contact_slip_loss':2*contact['contact_slip']}
    losses['raw23_reach_loss']=4*reduce_channels(robust(root_reach(world,target)/.05),active)
    root=world[:,:,0]
    losses['raw23_root_dynamics_loss']=2*multiscale_dynamics(root,truth[:,:,0],valid)
    relative=world[:,:,1:22]-world[:,:,:1];ref=truth[:,:,1:22]-truth[:,:,:1]
    losses['raw23_body_dynamics_loss']=multiscale_dynamics(relative,ref,valid)
    r=raw_rotations(motion);g=raw_rotations(model._encode_motion(data).detach())
    # Broad local data prior, no exact incompatible arm endpoint teacher.
    losses['raw23_pose_envelope_loss']=reduce_channels(envelope_values(r,model.posture_prior_joints,model.posture_prior_mean,model.posture_prior_precision,model.posture_prior_threshold),valid)
    from utils.foot_geometry import coordinates
    foot_radius=coordinates(r,model.foot_pose_center,model.foot_pose_radius).norm(dim=-1)
    losses['raw23_foot_limit_loss']=model.foot_pose_weights['limit']*reduce_channels(F.relu(foot_radius-1).square(),valid)
    if getattr(model,'natural_arm_v18_enabled',False):
        losses['raw23_arm_prior_loss']=8*reduce_channels(F.relu(model.natural_arm_prior.score(r)-1).square(),valid)
    six=motion[...,:132].reshape(*valid.shape,22,6);a,b=six[...,:3],six[...,3:]
    losses['raw23_rotation_geometry_loss']=10*reduce_channels((a.norm(dim=-1)-1).square()+(b.norm(dim=-1)-1).square()+(a*b).sum(-1).square(),valid)
    losses['raw23_self_collision_loss']=20*reduce_channels(scoped_body_self_collision(world).square(),valid)
    pair=pair_depth(world);losses['raw23_pair_collision_loss']=20*reduce_channels(pair.square().flatten(-2).repeat_interleave(2,0),valid)
    sole,_=sole_heights(model,motion,data)
    losses['raw23_floor_loss']=penetration_loss(sole,valid)
    # At least one foot supports; planned swing feet retain their lift.
    losses['raw23_floating_loss']=reduce_channels(robust(F.relu(sole.amin(-1)-.03)/.03),valid)
    support=support_values(world,model.last_motion_plan['position'],model.last_motion_plan['rotation'],model.last_gait_plan['book_table'],valid)
    losses['raw23_support_loss']=reduce_channels(robust(support['excess']/.05),support['support_mask'])
    losses['raw23_landing_loss']=reduce_channels(robust(support['landing_error']/.05).mean(-1),support['landing_mask'])
    losses['raw23_object_loss']=model._object_penetration_loss(motion,condition,motion.new_zeros(len(motion)))
    if getattr(model, 'root_workspace_v34_enabled', False):
        from mix.motion.pair.root_workspace import loss as root_workspace_loss
        losses['root_workspace_v34_loss'] = root_workspace_loss(model, motion, data)
    # Pure orientation increments, including head, are not hidden by root motion.
    delta=r[:,:-1,:22].transpose(-1,-2)@r[:,1:,:22];gd=g[:,:-1,:22].transpose(-1,-2)@g[:,1:,:22]
    speed=(delta-torch.eye(3,device=r.device)).flatten(-2).norm(dim=-1)
    limit=(gd-torch.eye(3,device=r.device)).flatten(-2).norm(dim=-1).detach()+.03
    losses['raw23_angular_excess_loss']=reduce_channels(robust(F.relu(speed-limit)/.1),valid[:,1:]*valid[:,:-1])
    if getattr(model,'constraint_completion_v35_enabled',False):
        from mix.motion.objectives.gait_constraints import losses as gait_losses
        losses.update(gait_losses(model,motion,data,world,truth,r,g,sole))
    if getattr(model,'body_standing_v24_enabled',False):
        from mix.motion.pair.body_standing import losses as body24_losses
        losses.update(body24_losses(model,motion,data))
    return losses

def pred_rollout(model,data,steps=20,gradient_steps=3):
    from mix.motion.checkpoint_io import inference
    source=inference(data)
    b,t=data['frame_valid'].shape
    x=torch.randn(b,t,model.input_feats,device=data['frame_valid'].device)
    for i in range(steps):
        with torch.set_grad_enabled(i>=steps-gradient_steps):
            x=x-model._predict_velocity(x,source,x.new_full((b,),1-i/steps))/steps
    motion=model._decode_motion(x,frame_valid=data['frame_valid'])
    return pred_losses(model,motion,data),motion
