import math

import torch

import torch.nn.functional as F

from mix.motion.gait.interaction_losses import (
    losses as original_losses, scoped_hand_input, hand_geometry,
)

from mix.motion.gait.locomotion import world_points, locomotion_losses

from mix.motion.objectives.posture import support_targets

from utils.distance import query_distance

def init_revised(model, config):
    from mix.motion.gait.foot_ablation import init_foot_ablation
    init_foot_ablation(model, config)
    if not model.round6_enabled:
        raise ValueError('Revised motion requires round6 fixed-world representation')
    from mix.motion.gait.hand_fit import init_hand_fit
    init_hand_fit(model,config)
    from mix.motion.gait.hand_recovery import init_recovery
    init_recovery(model,config)
    model.physical_time_floor = float(getattr(config, 'physical_time_floor', .25))
    if not 0 < model.physical_time_floor <= 1:
        raise ValueError('Invalid physical time floor')
    model.rollout_steps = int(getattr(config, 'rollout_steps', 4))
    model.rollout_weight = float(getattr(config, 'rollout_weight', .25))
    model.revised_solver_iterations = int(getattr(config, 'revised_solver_iterations', 8))
    model.revised_exact_retries = int(getattr(config, 'revised_exact_retries', 2))
    names = dict(plan_reach=15., plan_contact_frame=8., plan_support_recall=2.)
    if getattr(model, 'round9_enabled', False):
        names.pop('plan_support_recall')
    for name, default in names.items():
        setattr(model, name+'_weight', float(getattr(config, name+'_weight', default)))
    model.posture_loss_names = model.posture_loss_names + tuple(names)
    from mix.motion.gait.spacing import init_spacing
    init_spacing(model,config)
    from mix.motion.gait.generated_spacing import init_generated_spacing
    init_generated_spacing(model,config)
    from mix.motion.gait.swing import init_swing
    init_swing(model,config)
    model.hand_surface_grasp_weight = float(getattr(config, 'hand_surface_grasp_weight', 8.))
    model.hand_loss_names = model.hand_loss_names + ('hand_surface_grasp',)
    from mix.motion.objectives.temporal import WEIGHTS
    model.temporal_training_enabled = bool(getattr(config, 'temporal_training_enabled', False))
    if model.temporal_training_enabled:
        model.posture_loss_names += tuple(WEIGHTS)
    for name, default in WEIGHTS.items():
        value = float(getattr(config, name+'_weight', default))
        if not math.isfinite(value) or value < 0:
            raise ValueError(name)
        setattr(model, name+'_weight', value)
    from mix.motion.gait.contact_step_dynamics import init_round8
    init_round8(model,config)

def palm_surface(model, vertices, target):
    """Closest actual palmar vertex per hand; target remains on the object.

    Discrete correspondence is detached, just as in ICP. Skinning stays fully
    differentiable. Report centroid error separately for historical comparisons.
    """
    points = []
    for h in range(2):
        patch = vertices[:, :, getattr(model.sparse_hands, 'palm_'+str(h))]
        nearest = (patch.detach()-target[:, :, h, None]).square().sum(-1).argmin(-1)
        points.append(patch.gather(2, nearest[..., None, None].expand(-1,-1,1,3)).squeeze(2))
    return torch.stack(points, 2)

def prepare_hand_supervision(model, data, gt=None):
    from mix.motion.gait.hand_fit import prepare_supervision
    if getattr(model,'hand_recovery_enabled',False):
        from mix.motion.gait.hand_recovery import preserve_grasp_intent
        preserve_grasp_intent(data)
    prepare_supervision(model,data,gt)

def contact_loss(model, x, data, t=None):
    if getattr(model,'round8_enabled',False):
        from mix.motion.gait.contact_step_dynamics import contact_loss as compute
        return compute(model,x,data,t)
    hv, hn, _ = hand_geometry(model, scoped_hand_input(model, x))
    target = data['contact_points'].squeeze(2)
    point = palm_surface(model, hv, target)
    distance = (point-target).norm(dim=-1)
    excess=(distance-.01).clamp_min(0)
    # Retain the old Huber scale; switching its implementation must not
    # accidentally amplify the contact weight by 1/beta.
    error = .05*F.smooth_l1_loss(excess, torch.zeros_like(excess), beta=.05, reduction='none')
    if model.hand_fit_enabled:
        if getattr(model,'hand_recovery_enabled',False):
            from mix.motion.gait.hand_recovery import recovery_state
            error=.5*recovery_state(model,hv,hn,data)['reach']
        else:
            from mix.motion.gait.hand_fit import hand_fit_state
            error=.5*hand_fit_state(model,hv,hn,data)['reach']
    mask = data['contact_valid'].squeeze(2)*data['frame_valid'][...,None]
    weight = 1. if t is None else model.time_weight(t)[:,None,None]
    return (error*mask*weight).sum()/mask.sum().clamp_min(1)

def losses(model, x, gt, data, t, native, target_native):
    if getattr(model,'round8_enabled',False):
        from mix.motion.gait.contact_step_dynamics import geometry,training_losses
        hv,hn,state=geometry(model,x,data,consume=True)
        palms=model.sparse_hands.palms(hv)
    else:
        hv, hn, palms = hand_geometry(model, scoped_hand_input(model, x))
    result = original_losses(model, x, gt, data, t, native, target_native,hand_state=(hv,hn,palms))
    if getattr(model,'round8_enabled',False):
        result.update(training_losses(model,x,gt,hv,hn,state,data,t))
        return result
    if getattr(model,'hand_recovery_enabled',False):
        from mix.motion.gait.hand_recovery import training_losses
        result.update(training_losses(model,hv,hn,data,t))
        return result
    target = data['contact_points'].squeeze(2)
    point = palm_surface(model, hv, target)
    active = data['contact_valid'].squeeze(2)*data['frame_valid'][...,None]
    weight = model.time_weight(t)[:,None,None]
    result['hand_reach_loss'] = ((point-target).square().sum(-1)*active*weight).sum()/active.sum().clamp_min(1)*model.hand_reach_weight
    # Only accepted grasp pseudo labels assert opposing finger contact.
    # All active palms still receive reach, normal, tracking and collision.
    grasp = data['grasp_valid']*active
    tips = hv[:, :, model.hand_tip_sparse_indices].reshape(*x.shape[:2],2,5,3)
    signed, known = query_distance(tips.flatten(2,3), data)
    signed = signed.reshape(*x.shape[:2],2,5)
    known = known.reshape_as(signed)
    thumb = signed[...,0].square()
    others = signed[...,1:].square().topk(2, largest=False).values.mean(-1)
    valid = grasp*known.all(-1)
    result['hand_surface_grasp_loss'] = ((thumb+others)*valid*weight).sum()/valid.sum().clamp_min(1)*model.hand_surface_grasp_weight
    if model.hand_fit_enabled:
        from mix.motion.gait.hand_fit import hand_fit_state,swept_hand_depth,band_energy
        state=hand_fit_state(model,hv,hn,data)
        reduce=lambda v,mask:(v*mask*weight).sum()/mask.sum().clamp_min(1)
        result['hand_reach_loss']=reduce(state['reach'],active)*model.hand_reach_weight
        result['hand_normal_loss']=reduce(state['orientation'],active)*model.hand_normal_weight
        depth=swept_hand_depth(model,hv,data,state)
        result['hand_collision_loss']=reduce(depth,data['frame_valid'][...,None].expand_as(depth))*model.hand_collision_weight
        # Only accepted grasp pseudo supervision asks thumb + other fingers to
        # approach separate object surface locations. Never one shared point.
        tip_error=band_energy(signed.abs(),model.hand_fit_tolerance_m,
                              model.hand_fit_preferred_gap_m,model.hand_fit_near_weight)
        grasp_error=tip_error[...,0]+tip_error[...,1:].topk(2,largest=False).values.mean(-1)
        safe=(state['penetration']<=model.hand_penetration_tolerance_m)&state['known']
        grasp_error=torch.where(safe,grasp_error,grasp_error.detach())
        result['hand_surface_grasp_loss']=reduce(grasp_error,valid)*model.hand_surface_grasp_weight
    return result

def planner_losses(model, data, gt, target_native):
    plan = model.last_motion_plan
    frame = data['frame_valid']
    active = data['contact_valid'].squeeze(2)*frame[...,None]
    truth = world_points(target_native.detach(), data)
    frame_rotation = data['motion_frame'][...,:3,:3]
    rotation = frame_rotation@model.rotations(gt.detach())[:,:,0]
    target = torch.einsum('btij,bthj->bthi',frame_rotation,data['contact_points'].squeeze(2))+data['motion_frame'][...,None,:3,3]
    shoulders = truth[:,:,[16,17]]
    local_shoulders = torch.einsum('btji,bthj->bthi',rotation,shoulders-truth[:,:,0,None])
    planned_shoulders = torch.einsum('btij,bthj->bthi',plan['rotation'],local_shoulders)+plan['position'][...,None,:]
    length = ((truth[:,:,[18,19]]-shoulders).norm(dim=-1)
              +(truth[:,:,[20,21]]-truth[:,:,[18,19]]).norm(dim=-1)+.06)
    reach = F.relu((target-planned_shoulders).norm(dim=-1)-length+.02).square()
    # A GT-relative contact vector jointly supervises stance AND facing. It
    # does not equate body heading to object orientation or pull generated root
    # through the isolated hand objective.
    desired = torch.einsum('btji,bthj->bthi',rotation,target-truth[:,:,0,None])
    planned = torch.einsum('btji,bthj->bthi',plan['rotation'],target-plan['position'][...,None,:])
    local_error = F.smooth_l1_loss(planned,desired,beta=.1,reduction='none').mean(-1)
    result = dict(plan_reach_loss=(reach*active).sum()/active.sum().clamp_min(1)*model.plan_reach_weight,
                plan_contact_frame_loss=(local_error*active).sum()/active.sum().clamp_min(1)*model.plan_contact_frame_weight)
    if not getattr(model, 'round9_enabled', False):
        labels = data.get('support_labels')
        valid = data.get('support_label_valid')
        if labels is None:
            labels,valid=support_targets(truth[:,:,60:66],frame,model.motion_fps,model.support_height_m,model.support_speed_mps)
        probability = plan['support_logits'].sigmoid()
        mask = valid[...,None]*frame[...,None]
        missed = ((1-probability)*labels*mask).sum()/(labels*mask).sum().clamp_min(1)
        false = (probability*(1-labels)*mask).sum()/((1-labels)*mask).sum().clamp_min(1)
        result['plan_support_recall_loss']=(missed+.5*false)*model.plan_support_recall_weight
    from mix.motion.gait.spacing import planner_spacing_losses
    result.update(planner_spacing_losses(model,data,gt,target_native))
    return result
