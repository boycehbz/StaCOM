import torch

import torch.nn.functional as F

from mix.motion.objectives.feasibility import balanced

from utils.foot_geometry import raw_rotations

from utils.body import native_from_motion

from mix.motion.gait.locomotion import world_points

from mix.motion.objectives.posture import envelope_values,bend_coordination_loss

from mix.motion.objectives.body_self_collision import scoped_body_self_collision

from model.amp_features import angular_velocity

VERSION='double_recorded_fullbody_posture_amp_v12'

WEIGHTS=dict(rotation_unit=100.,rotation_orth=100.,root_rotation=45.,body_rotation=100.,
    root_turn=30.,plan_geometry=.5,
    torso_coordination=5.,joint_envelope=1.,body_angular_velocity=.05,
    body_angular_acceleration=.001,world_upright=20.,world_torso=20.,
    bend_coordination=3.,body_self_collision=20.,body_pair_collision=20.)

SEGMENTS=((0,3,.09),(3,9,.10),(9,12,.09),(1,4,.055),(2,5,.055),
          (4,7,.045),(5,8,.045),(16,18,.04),(17,19,.04),(18,20,.03),(19,21,.03))

def pair_distances(native):
    if len(native)%2:raise ValueError('Body collisions require paired actors')
    alpha=torch.linspace(0,1,5,device=native.device,dtype=native.dtype)
    points=torch.stack([native[:,:,a,None]*(1-alpha[None,None,:,None])+
                        native[:,:,b,None]*alpha[None,None,:,None] for a,b,_ in SEGMENTS],2)
    a,b=points[0::2],points[1::2]
    shape=a.shape
    distance=torch.cdist(a.flatten(2,3),b.flatten(2,3))
    return distance.reshape(*shape[:2],len(SEGMENTS),5,len(SEGMENTS),5).amin((3,5))

def pair_depth(native,reference=None):
    distance=pair_distances(native)
    radius=native.new_tensor([r for _,_,r in SEGMENTS])
    clearance=radius[:,None]+radius[None,:]
    # Preserve legitimate close recorded interactions. GT only affects losses.
    if reference is not None:clearance=torch.minimum(clearance,pair_distances(reference.detach()))
    return F.relu(clearance-distance)

def losses(model,motion,raw,data):
    valid=data['frame_valid'].to(motion)
    target=model._encode_motion(data).detach()
    fixed=torch.cat((motion[...,:312],motion[...,312:322].detach(),motion[...,322:]),-1)
    native=native_from_motion(model,fixed,vertices=False)[1]
    truth=data['native_joints'].detach()
    rot=raw_rotations(motion);gtrot=raw_rotations(target)
    six=raw[...,:132].reshape(*valid.shape,22,6);a,b=six[...,:3],six[...,3:]
    chord=lambda a,b:(a-b).square().sum((-1,-2))/8
    values=dict(rotation_unit=balanced(((a.norm(dim=-1)-1).square()+(b.norm(dim=-1)-1).square()).mean(-1),valid),
        rotation_orth=balanced((a*b).sum(-1).square().mean(-1),valid),
        root_rotation=balanced(chord(rot[:,:,0],gtrot[:,:,0]),valid),
        body_rotation=balanced(chord(rot[:,:,1:22],gtrot[:,:,1:22]).mean(-1),valid),
        torso_coordination=balanced(chord(rot[:,:,3]@rot[:,:,6]@rot[:,:,9],gtrot[:,:,3]@gtrot[:,:,6]@gtrot[:,:,9]),valid),
        joint_envelope=balanced(envelope_values(rot,model.posture_prior_joints,model.posture_prior_mean,
                    model.posture_prior_precision,model.posture_prior_threshold).mean(-1),valid))
    world=world_points(native,data);gtworld=world_points(truth,data)
    rootrot=data['motion_frame'][...,:3,:3]@rot[:,:,0]
    gtrootrot=data['motion_frame'][...,:3,:3]@gtrot[:,:,0]
    values['world_upright']=balanced((rootrot[...,1,:]-gtrootrot[...,1,:]).square().sum(-1),valid)
    torso=F.normalize(world[:,:,12]-world[:,:,0],dim=-1)
    gttorso=F.normalize(gtworld[:,:,12]-gtworld[:,:,0],dim=-1)
    values['world_torso']=balanced((torso-gttorso).square().sum(-1),valid)
    velocity=angular_velocity(rot[:,:,1:22],model.motion_fps)
    gtvelocity=angular_velocity(gtrot[:,:,1:22],model.motion_fps)
    pair=valid[:,1:]*valid[:,:-1];triple=pair[:,1:]*valid[:,:-2]
    values['root_turn']=balanced(chord(rot[:,:-1,0].transpose(-1,-2)@rot[:,1:,0],
        gtrot[:,:-1,0].transpose(-1,-2)@gtrot[:,1:,0]),pair)
    plan_six=model.last_motion_plan['rotation6d'];pa,pb=plan_six[...,:3],plan_six[...,3:]
    values['plan_geometry']=balanced((pa.norm(dim=-1)-1).square()+(pb.norm(dim=-1)-1).square()+(pa*pb).sum(-1).square(),valid)
    error=velocity-gtvelocity
    values['body_angular_velocity']=balanced(F.smooth_l1_loss(error[:,1:],torch.zeros_like(error[:,1:]),beta=.5,reduction='none').mean((-1,-2)),pair)
    accel=torch.diff(error[:,1:],dim=1)*model.motion_fps
    values['body_angular_acceleration']=balanced(F.smooth_l1_loss(accel,torch.zeros_like(accel),beta=2.,reduction='none').mean((-1,-2)),triple) if motion.shape[1]>2 else motion.sum()*0
    values['bend_coordination']=bend_coordination_loss(model,motion,target,data,native,truth)
    selfdepth=scoped_body_self_collision(world)
    values['body_self_collision']=balanced(selfdepth.square().mean(-1)+.5*selfdepth.square().amax(-1),valid)
    depth=pair_depth(world,gtworld)
    cost=depth.square().mean((-1,-2))+.5*depth.square().amax((-1,-2))
    values['body_pair_collision']=balanced(cost.repeat_interleave(2,0),valid)
    if set(model.posture_v12_weights)!=set(WEIGHTS):raise ValueError('Incomplete posture weights')
    result = {'posture_'+k+'_loss':v*model.posture_v12_weights[k] for k,v in values.items()}
    if getattr(model, 'natural_arm_v18_enabled', False):
        from mix.motion.pair.natural_arm import training_losses
        result.update(training_losses(model, motion, target, valid))
    return result

def forward(model,data):
    if getattr(model,'raw_constraints_v22_enabled',False):
        from mix.motion.pair.training import aligned_training_data
        data=aligned_training_data(data)
    from mix.motion.pair.forward_contact import forward as base
    result,motion,raw=base(model,data,return_motion=True)
    result.update(losses(model,motion,raw,data))
    model.last_training_motion=motion
    return result

def rollout(model,data,steps=8):
    from mix.motion.pair.forward_contact import rollout as base
    result,motion,raw=base(model,data,steps,return_motion=True)
    result.update(losses(model,motion,raw,data))
    return result,motion

@torch.no_grad()
def actor_metrics(model,motion,data):
    valid=data['frame_valid'];r=raw_rotations(motion);g=raw_rotations(model._encode_motion(data))
    native=native_from_motion(model,motion,vertices=False)[1]
    world=world_points(native,data)
    velocity=angular_velocity(r[:,:,1:22],model.motion_fps)[:,1:]
    gv=angular_velocity(g[:,:,1:22],model.motion_fps)[:,1:]
    angle=((r[:,:,1:22].transpose(-1,-2)@g[:,:,1:22]).diagonal(dim1=-1,dim2=-2).sum(-1)-1)/2
    rotation=torch.acos(angle.clamp(-1,1)).mean(-1)
    torso=r[:,:,3]@r[:,:,6]@r[:,:,9];gt=g[:,:,3]@g[:,:,6]@g[:,:,9]
    terr=torch.acos(((torso.transpose(-1,-2)@gt).diagonal(dim1=-1,dim2=-2).sum(-1).sub(1)/2).clamp(-1,1))
    depth=pair_depth(world).amax((-1,-2)).repeat_interleave(2,0)
    selfdepth=scoped_body_self_collision(world).amax(-1)
    acc=torch.diff(velocity,dim=1)*model.motion_fps;gacc=torch.diff(gv,dim=1)*model.motion_fps
    arm_score=model.natural_arm_prior.score(r) if getattr(model,'natural_arm_v18_enabled',False) else None
    rows=[]
    for b in range(len(motion)):
        mask=valid[b]>.5;triple=(valid[b,2:]*valid[b,1:-1]*valid[b,:-2])>.5
        rows.append(dict(body_rotation_error_rad=float(rotation[b,mask].mean()),torso_rotation_error_rad=float(terr[b,mask].mean()),
            body_angular_acceleration_radps2=float(acc[b,triple].norm(dim=-1).mean()) if triple.any() else 0.,
            body_angular_acceleration_error_radps2=float((acc[b,triple]-gacc[b,triple]).norm(dim=-1).mean()) if triple.any() else 0.,
            body_pair_depth_max_m=float(depth[b,mask].max()),body_self_depth_max_m=float(selfdepth[b,mask].max())))
        if arm_score is not None:
            rows[-1].update(arm_prior_excess_max=float(torch.relu(arm_score[b,mask]-1).max()),
                arm_prior_outside_fraction=float((arm_score[b,mask]>1).float().mean()))
    return rows
