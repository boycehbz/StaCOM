import math

import torch

import torch.nn.functional as F

from utils.hand_geometry import transform_points, motion_frame

from utils.body import palm_frames

from mix.motion.gait.hand_recovery import recovery_state

SETTINGS = dict(round8_contact_tolerance_m=.01, round8_exterior_gap_m=.003,
    round8_contact_angle_deg=30., round8_contact_acceleration_weight=.03,
    round8_rotation_velocity_weight=.2, round8_step_path_weight=6.,
    round8_step_velocity_weight=.5, round8_solver_contact_weight=1200.,
    round8_solver_tracking_weight=8., round8_solver_rotation_weight=4.,
    round8_solver_normal_weight=200., round8_solver_collision_weight=3000.,
    round8_solver_iterations=24., round8_hand_trust_deg=100.,
    round8_step_phase_weight=2.)

HAND_LOSSES = ('hand_contact_acceleration', 'hand_rotation_velocity')

STEP_LOSSES = ('step_path', 'step_velocity', 'step_phase')

ARM_JOINTS = (13,14,16,17,18,19,20,21)

def init_round8(model, config):
    model.round8_enabled=bool(getattr(config,'round8_enabled',False))
    for key,default in SETTINGS.items():
        value=float(getattr(config,key,default))
        if not math.isfinite(value) or value<=0:raise ValueError(key)
        setattr(model,key,value)
    if not model.round8_enabled:return
    if not (model.hand_recovery_enabled and model.swing_enabled and model.round6_revised_enabled):
        raise ValueError('Round8 requires recovered hands and cached swing supervision')
    if not model.hand_penetration_tolerance_m < model.round8_exterior_gap_m < model.round8_contact_tolerance_m:
        raise ValueError('Round8 exterior gap must fit inside the contact tolerance')
    if model.round8_contact_angle_deg>=90:raise ValueError('Invalid palm facing angle')
    model.hand_loss_names+=HAND_LOSSES
    if not getattr(model, 'round9_enabled', False):
        model.locomotion_loss_names+=STEP_LOSSES

def huber(value, beta=.01):
    return F.smooth_l1_loss(value,torch.zeros_like(value),beta=beta,reduction='none')

def contact_state(model, vertices, native, data, recovery=None):
    state=recovery_state(model,vertices,native,data) if recovery is None else recovery
    point=model.sparse_hands.palms(vertices)
    target=data['contact_points'].squeeze(2)
    normal=F.normalize(data['contact_normals'].squeeze(2),dim=-1)
    normal_valid=data['contact_normals'].squeeze(2).norm(dim=-1)>.5
    goal=target+model.round8_exterior_gap_m*normal
    error=point-goal
    distance=(point-target).norm(dim=-1)
    side=((point-target)*normal).sum(-1)
    # The same anatomical material anchor in every frame, no nearest-vertex
    # switches and no centroid-vs-contact mismatch between fit and tracking.
    relative=transform_points(point,motion_frame(data),data['obj_pose'])
    relative_goal=transform_points(goal,motion_frame(data),data['obj_pose'])
    residual=relative-relative_goal
    exterior=F.relu(model.round8_exterior_gap_m-side)*normal_valid
    fit=huber(error.norm(dim=-1),.01)+2*huber(F.relu(distance-model.round8_contact_tolerance_m),.01)+2*huber(exterior,.005)
    alignment=-(palm_frames(native)[...,2]*model.palm_normal_sign[None,None,:,None]*normal).sum(-1)
    orientation=(1-alignment).clamp_min(0)*normal_valid
    # Reach remains live even during penetration; recovery supplies an outward
    # route as a simultaneous objective rather than switching reach off.
    state.update(point=point,goal=goal,distance=distance,side=side,residual=residual,
        reach=fit,orientation=orientation,alignment=alignment,normal_valid=normal_valid)
    state['basic_fit']=((distance<=model.round8_contact_tolerance_m)&(side>=-model.hand_penetration_tolerance_m)
        &(alignment>=math.cos(math.radians(model.round8_contact_angle_deg)))&normal_valid
        &(state['penetration']<=model.hand_penetration_tolerance_m)&state['known'])
    return state

def relative_dynamics(state, data, fps):
    active=(data['contact_valid'].squeeze(2)>.5)*data['frame_valid'][...,None]
    pair=active[:,1:]*active[:,:-1]
    triple=pair[:,1:]*active[:,:-2]
    velocity=torch.diff(state['residual'],dim=1)*fps
    acceleration=torch.diff(velocity,dim=1)*fps
    return velocity,acceleration,pair,triple

def geometry(model, x, data, consume=False):
    cache=data.pop('_round8_geometry',None)
    if cache is not None and cache[0] is x:return cache[1:]
    from mix.motion.gait.interaction_losses import scoped_hand_input,hand_geometry
    vertices,native,_=hand_geometry(model,scoped_hand_input(model,x))
    state=contact_state(model,vertices,native,data)
    if not consume:data['_round8_geometry']=(x,vertices,native,state)
    return vertices,native,state

def contact_loss(model,x,data,t=None):
    _,_,state=geometry(model,x,data)
    active=(data['contact_valid'].squeeze(2)>.5)*data['frame_valid'][...,None]
    weight=1. if t is None else model.time_weight(t)[:,None,None]
    return (state['reach']*active*weight).sum()/active.sum().clamp_min(1)

def training_losses(model,x,gt,vertices,native,state,data,t):
    from mix.motion.gait.hand_recovery import training_losses as recovery_losses
    from mix.motion.gait.interaction_losses import scoped_hand_input
    from utils.rotation_conversions import matrix_to_axis_angle
    # Keep all-finger outward recovery and weak geometric grasp supervision.
    result=recovery_losses(model,vertices,native,data,t,state=state)
    active=(data['contact_valid'].squeeze(2)>.5)*data['frame_valid'][...,None]
    weight=model.time_weight(t)[:,None,None]
    reduce=lambda error,mask:(error*mask*weight).sum()/mask.sum().clamp_min(1)
    velocity,acceleration,pair,triple=relative_dynamics(state,data,model.motion_fps)
    result['hand_tracking_loss']=reduce(huber(velocity,.1).mean(-1),pair)*model.hand_tracking_weight
    result['hand_contact_acceleration_loss']=reduce(huber(acceleration,2.).mean(-1),triple)*model.round8_contact_acceleration_weight
    # Match recorded arm dynamics, not zero speed. Rejecting a pseudo wrist
    # label does not remove reach/tracking, but must still exclude that pose.
    rot=model.rotations(scoped_hand_input(model,x))[:,:,ARM_JOINTS]
    truth=model.rotations(gt.detach())[:,:,ARM_JOINTS]
    a=matrix_to_axis_angle(rot[:,1:]@rot[:,:-1].transpose(-1,-2))*model.motion_fps
    b=matrix_to_axis_angle(truth[:,1:]@truth[:,:-1].transpose(-1,-2))*model.motion_fps
    mask=(data['frame_valid'][:,1:]*data['frame_valid'][:,:-1])[...,None].expand(*a.shape[:3]).clone()
    if 'wrist_label_valid' in data:mask[...,-2:]*=data['wrist_label_valid'][:,1:]*data['wrist_label_valid'][:,:-1]
    result['hand_rotation_velocity_loss']=reduce(huber(a-b,1.).mean(-1),mask)*model.round8_rotation_velocity_weight
    return result

def step_losses(model, scoped_native, target_native, data, t):
    from mix.motion.gait.locomotion import world_points
    from mix.motion.gait.swing import foot_geometry,targets
    pred=world_points(scoped_native,data);truth=world_points(target_native.detach(),data)
    feet,_=foot_geometry(pred);gtfeet,_=foot_geometry(truth)
    relative=feet-pred[:,:,0,None];desired=gtfeet-truth[:,:,0,None]
    frame=data['frame_valid'];weight=model.time_weight(t)[:,None,None]
    mean=lambda value,mask:(value*mask*weight).sum()/mask.expand_as(value).sum().clamp_min(1)
    path=huber(relative-desired,.02).mean(-1)
    speed=huber((torch.diff(relative,dim=1)-torch.diff(desired,dim=1))*model.motion_fps,.25).mean(-1)
    target=targets(model,target_native,data)
    logits=model.last_motion_plan['support_logits'].reshape(*frame.shape,2,3)
    # A foot is planted if any heel/toe point supports it. Only decisive GT
    # stance/swing labels supervise the phase; unknown is not called airborne.
    probability=logits.sigmoid().amax(-1)
    known=(target['stance']|target['swing'])*frame[...,None]
    phase=F.binary_cross_entropy(probability.clamp(1e-5,1-1e-5),target['stance'].to(probability),reduction='none')
    return dict(step_path_loss=mean(path,frame[...,None])*model.round8_step_path_weight,
        step_velocity_loss=mean(speed,(frame[:,1:]*frame[:,:-1])[...,None])*model.round8_step_velocity_weight,
        step_phase_loss=mean(phase,known)*model.round8_step_phase_weight)

def solver_dynamics(model,state,rotations,data):
    """Final pose continuity and contact retention in one optimization score."""
    from utils.rotation_conversions import matrix_to_axis_angle
    velocity,acceleration,pair,triple=relative_dynamics(state,data,model.motion_fps)
    score=rotations.new_zeros(rotations.shape[:2])
    score[:,1:]+=model.round8_solver_tracking_weight*(huber(velocity,.1).mean(-1)*pair).sum(-1)/pair.sum(-1).clamp_min(1)
    score[:,2:]+=.03*(huber(acceleration,2.).mean(-1)*triple).sum(-1)/triple.sum(-1).clamp_min(1)
    # Penalize angular acceleration of the final rotations, not of individual
    # update increments. No hard acceleration veto and no output rollback.
    angular=matrix_to_axis_angle(rotations[:,1:]@rotations[:,:-1].transpose(-1,-2))*model.motion_fps
    change=torch.diff(angular,dim=1)*model.motion_fps
    valid=data['frame_valid'][:,2:]*data['frame_valid'][:,1:-1]*data['frame_valid'][:,:-2]
    rotation_score=torch.zeros_like(score)
    rotation_score[:,2:]=model.round8_solver_rotation_weight*huber(change,10.).mean((-1,-2))*valid
    return score,rotation_score

def metrics(model,state,active,data):
    count=active.sum().clamp_min(1)
    velocity,_,pair,_=relative_dynamics(state,data,model.motion_fps)
    rate=lambda value:float((value*active).sum()/count)
    return dict(contact_fit_tolerance_m=model.round8_contact_tolerance_m,
        contact_anchor_distance_m=rate(state['distance']),
        contact_anchor_within_1cm_rate=rate(state['distance']<=model.round8_contact_tolerance_m),
        contact_exterior_rate=rate(state['side']>=-model.hand_penetration_tolerance_m),
        contact_relative_slip_mps=float((velocity.norm(dim=-1)*pair).sum()/pair.sum().clamp_min(1)))
