"""Round6: scoped interaction losses and coupled support/collision refinement."""
import math
import torch
import torch.nn.functional as F
from utils.hand_geometry import SparseHandDecoder,motion_frame,transform_points
from utils.distance import collision_values,self_collision
from utils.body import native_from_motion,palm_frames
from mix.motion.objectives.posture import support_targets
from mix.motion.gait.locomotion import world_points
from utils.rotation_conversions import axis_angle_to_matrix,matrix_to_rotation_6d

DEFAULTS=dict(hand_reach=200.,hand_rotation=10.,hand_joint=30.,hand_velocity=5.,hand_orientation=2.,
             hand_tracking=2.,hand_normal=2.,hand_collision=40.,hand_opposition=2.,
             world_upright=10.,world_torso=10.,stance_anchor=8.,self_collision=20.)


def init_round6(model,config):
    model.round6_loss_names=tuple(DEFAULTS)
    model.hand_loss_names=model.round6_loss_names
    if getattr(model, 'round9_enabled', False):
        model.hand_loss_names=tuple(n for n in model.hand_loss_names if n!='stance_anchor')
    for key,value in DEFAULTS.items():setattr(model,key+'_weight',float(getattr(config,key+'_weight',value)))
    model.sparse_hands=SparseHandDecoder(model.smpl.model)
    tip_ids=torch.stack([(model.sparse_hands.ids==v).nonzero().flatten()[0] for v in model.smpl.tip_vertices])
    model.register_buffer('hand_tip_sparse_indices',tip_ids,persistent=False)
    model.closed_loop_iterations=int(getattr(config,'closed_loop_iterations',12))
    model.closed_loop_passes=int(getattr(config,'closed_loop_passes',2))
    model.register_buffer('support_positive_weight',torch.tensor(float(getattr(config,'support_positive_weight',3.))))
    model.last_closed_loop_metrics={}
    model.round6_cache_root=str(getattr(config,'round6_cache_root','motion_model_result/motion_model_round6/window_cache'))
    model.register_buffer('palm_normal_sign',model.sparse_hands.normal_sign.clone())


def scoped_hand_input(model,x,fingers=True):
    joints=model.contact_joint_scales.clone()
    if getattr(model,'hand_fit_enabled',False):joints[[0,3,6,9]]=0
    scale=torch.zeros_like(x[0,0]);scale[:312]=joints.repeat_interleave(6)
    if fingers:scale[132:312]=1
    return x.detach()+(x-x.detach())*scale


def wrist_frames(model,x):
    rotations=model.rotations(x)
    # SMPL-X pose output ordering: root + body, then left/right hands.
    frames=[]
    for chain in ((0,3,6,9,13,16,18,20),(0,3,6,9,14,17,19,21)):
        r=rotations[:,:,chain[0]]
        for j in chain[1:]:r=r@rotations[:,:,j]
        frames.append(r)
    return torch.stack(frames,2)


def hand_geometry(model,x):
    vertices,native=model.sparse_hands(model.smpl,x)
    return vertices,native,model.sparse_hands.palms(vertices)


def support_anchors(feet,support):
    """Freeze each heel/toe point only within its own contiguous stance."""
    B,T,K=support.shape
    index=torch.arange(T,device=feet.device)[None,:,None].expand(B,T,K)
    start=support.clone();start[:,1:]&=~support[:,:-1]
    selected=torch.where(start,index,0).cummax(1).values
    anchors=feet.gather(1,selected[...,None].expand(-1,-1,-1,3)).detach()
    return anchors


def losses(model,x,gt,data,t,native,target_native,hand_state=None):
    real=scoped_hand_input(model,x)
    hv,hn,palms=hand_geometry(model,real) if hand_state is None else hand_state
    frame=data['frame_valid'];active=data['contact_valid'].squeeze(2)*frame[...,None]
    confidence=data['hand_label_valid']*frame[...,None]
    target=data['contact_points'].squeeze(2)
    def reduce(v,mask):
        time=model.time_weight(t).reshape(len(x),*([1]*(v.ndim-1)))
        return (v*mask*time).sum()/mask.sum().clamp_min(1)
    gt_native=target_native.detach()
    rel=hn[:,:,25:55].reshape(*x.shape[:2],2,15,3)-hn[:,:,[20,21],None]
    gt_rel=gt_native[:,:,25:55].reshape_as(rel)-gt_native[:,:,[20,21],None]
    rel=torch.einsum('bthji,bthkj->bthki',wrist_frames(model,real),rel)
    gt_rel=torch.einsum('bthji,bthkj->bthki',wrist_frames(model,gt),gt_rel)
    pair=confidence[:,1:]*confidence[:,:-1]
    rot=model.rotations(real)[:,:,22:].reshape(*x.shape[:2],2,15,3,3)
    gtrot=model.rotations(gt)[:,:,22:].reshape_as(rot)
    normal=palm_frames(hn)[...,2]*model.palm_normal_sign[None,None,:,None]
    target_normal=F.normalize(data['contact_normals'].squeeze(2),dim=-1)
    depth,reliable=collision_values(hv,data)
    depth=add_swept_depth(depth,hv,data)
    hand_depth=torch.stack([depth[:,:,model.sparse_hands.side==h].amax(-1) for h in range(2)],-1)
    # Grasp pseudo acceptance is stricter than contact validity: non-grasps
    # still learn reach/tracking but are never forced into an opposing grasp.
    grasp=data.get('grasp_valid',torch.zeros_like(confidence))*active
    tips=hv[:,:,model.hand_tip_sparse_indices].reshape(*x.shape[:2],2,5,3)
    # Opposing directions relative to the supplied contact, invariant to world axes.
    directions=F.normalize(tips-target[...,None,:],dim=-1)
    opposition=(directions[:,:,:,0,None]*directions[:,:,:,1:]).sum(-1)
    values={
        'hand_reach':reduce((palms-target).square().sum(-1),active),
        'hand_rotation':reduce((rot-gtrot).square().sum((-1,-2)).mean(-1)/8,confidence),
        'hand_joint':reduce((rel-gt_rel).abs().mean((-1,-2)),confidence),
        'hand_velocity':reduce(((rel[:,1:]-rel[:,:-1])-(gt_rel[:,1:]-gt_rel[:,:-1])).abs().mean((-1,-2)),pair),
        'hand_orientation':reduce((palm_frames(hn)-palm_frames(gt_native)).square().mean((-1,-2)),confidence*active),
        'hand_tracking':reduce(F.smooth_l1_loss(((palms[:,1:]-palms[:,:-1])-(target[:,1:]-target[:,:-1]))*model.motion_fps,
                                              torch.zeros_like(palms[:,1:]),beta=.1,reduction='none').mean(-1),active[:,1:]*active[:,:-1]),
        'hand_normal':reduce((1+(normal*target_normal).sum(-1)).square(),active),
        'hand_collision':reduce(hand_depth,frame[...,None].expand_as(hand_depth)),
        'hand_opposition':reduce(torch.relu(opposition.topk(2,largest=False).values+.2).mean(-1),grasp),
    }
    pred=world_points(native,data);truth=world_points(gt_native,data)
    root=model.rotations(x)[:,:,0];gtroot=model.rotations(gt)[:,:,0]
    # Match GT tilt with respect to gravity, allowing recorded bending/turns.
    values['world_upright']=reduce((root[...,1,:]-gtroot[...,1,:]).square().sum(-1),frame)
    torso=F.normalize(pred[:,:,12]-pred[:,:,0],dim=-1)
    gt_torso=F.normalize(truth[:,:,12]-truth[:,:,0],dim=-1)
    values['world_torso']=reduce((torso-gt_torso).square().sum(-1),frame)
    if not getattr(model, 'round9_enabled', False):
        stance,_=support_targets(truth[:,:,60:66],frame,model.motion_fps,model.support_height_m,model.support_speed_mps)
        anchor=support_anchors(truth[:,:,60:66],stance>.5)
        values['stance_anchor']=reduce(F.smooth_l1_loss(pred[:,:,60:66],anchor,beta=.02,reduction='none').mean(-1),stance)
    if getattr(model, 'training_body_self_collision_enabled', False):
        from mix.motion.objectives.body_self_collision import scoped_body_self_collision
        body_depth = scoped_body_self_collision(native)
        values['self_collision'] = reduce(body_depth.square().mean(-1) +
                                          .5 * body_depth.square().amax(-1), frame)
    else:
        values['self_collision']=reduce(self_collision(native).square().mean(-1),frame)
    return {k+'_loss':v*getattr(model,k+'_weight') for k,v in values.items()}


def add_swept_depth(depth,vertices,data,tolerance=.003):
    if vertices.shape[1]<2:return depth
    local=transform_points(vertices,motion_frame(data),data['obj_pose'])
    sliced={k:(v[:,:-1] if k in ('obj_pose','motion_frame','frame_valid') else v) for k,v in data.items()}
    mask=data['frame_valid'][:,:-1]*data['frame_valid'][:,1:]
    swept=[]
    for fraction in (.25,.5,.75):
        middle=(1-fraction)*local[:,:-1]+fraction*local[:,1:]
        middle=transform_points(middle,sliced['obj_pose'],motion_frame(sliced))
        value,_=collision_values(middle,sliced,tolerance=tolerance)
        swept.append(value*mask[...,None])
    maximum=torch.stack(swept).amax(0)
    return torch.maximum(depth,torch.cat((maximum,torch.zeros_like(depth[:,-1:])),1))


def body_collision_loss(model,x,data,t=None,vertices=None):
    if vertices is None:vertices,_=model._decode_smpl(x)
    # All body regions + dense hand/wrist surface, shared full-mesh decode.
    # Body collision may move root/legs, but hand collision has a separate
    # restricted gradient path and must not drag the root via this objective.
    depth,_=collision_values(vertices[:,:,model.object_penetration_vertices],data)
    topk=getattr(model,'training_body_collision_topk',1)
    def aggregate(values):
        score=values.amax(-1)
        if topk>1:
            score=score+getattr(model,'training_body_collision_topk_gain',0.)*values.topk(min(topk,values.shape[-1]),dim=-1).values.mean(-1)
        return score
    split=getattr(model,'training_body_collision_torso_count',0)
    arm_ratio=getattr(model,'training_body_arm_collision_ratio',0.)
    def regional(values):
        if split and split<values.shape[-1]:
            return aggregate(values[...,:split])+arm_ratio*aggregate(values[...,split:])
        return aggregate(values)
    value=regional(depth)
    mask=data['frame_valid']
    reduce=lambda v,m:(v*m).sum()/m.sum().clamp_min(1) if t is None else model.time_reduce(v,m,t)
    result=reduce(value,mask)
    if x.shape[1]>1:
        # Quarter-frame samples in object coordinates capture crossings under
        # rigid object motion; still a discretized check, not a CCD proof.
        local=transform_points(vertices[:,:,model.object_penetration_vertices],motion_frame(data),data['obj_pose'])
        samples=(.5,) if getattr(model,'training_body_collision_midpoint_samples',3)==1 else (.25,.5,.75)
        for alpha in samples:
            mid=(1-alpha)*local[:,:-1]+alpha*local[:,1:]
            d={k:(v[:,:-1] if k in ('obj_pose','motion_frame','frame_valid') else v) for k,v in data.items()}
            mid=transform_points(mid,d['obj_pose'],motion_frame(d))
            dep,_=collision_values(mid,d)
            swept=regional(dep)
            result+=model.collision_midpoint_weight/len(samples)*reduce(swept,mask[:,:-1]*mask[:,1:])
    return result*model.penetration_loss_weight


def closed_loop(model,x,data):
    """Alternate locomotion/body and hand updates, accepting joint improvements.

    No human labels are read. Unresolved motion is explicitly quality-failed;
    this is not a guarantee that unconverged samples are physically valid.
    """
    frame=data['frame_valid'];active=data['contact_valid'].squeeze(2)*frame[...,None]
    model.closed_loop_trace=[]
    reference=x.detach();best=reference.clone()
    with torch.no_grad():
        verts,native=native_from_motion(model,best)
        feet=world_points(native,data)[:,:,60:66]
        probability=model.last_motion_plan['support_logits'].sigmoid()
        # Hysteresis prevents noisy support labels from flickering. Geometric
        # gate avoids pinning high swing feet even with overconfident logits.
        near=feet[...,1].abs()<.08
        support=torch.zeros_like(probability,dtype=torch.bool)
        for i in range(x.shape[1]):
            support[:,i]=(probability[:,i]>(.55 if i==0 else .4))&near[:,i]&(frame[:,i,None]>.5)
            if i>0:support[:,i]&=support[:,i-1]|(probability[:,i]>.6)
        # Heel/toe landmark vertices are not all on the lowest sole surface.
        # Preserve their individual clearances instead of flattening the foot.
        sole=torch.stack((verts[:,:,model.left_foot_vertices,1].amin(-1),verts[:,:,model.right_foot_vertices,1].amin(-1)),-1)
        grounded_feet=feet.clone();grounded_feet[...,1]-=sole.repeat_interleave(3,-1)
        anchors=support_anchors(grounded_feet,support)
        # Smooth landing/liftoff weight, independently for heel and toes.
        weight=support.float()
        if len(weight[0])>2:weight[:,1:-1]*=(support[:,:-2].float()+support[:,2:].float()+1)/3
        target=data['contact_points'].squeeze(2)
    def measure(candidate,phase=None):
        v,n=native_from_motion(model,candidate)
        hand=v[:,:,model.sparse_hands.ids];palm=model.sparse_hands.palms(hand)
        foot=world_points(n,data)[:,:,60:66]
        ids=torch.unique(torch.cat((model.object_penetration_vertices,model.sparse_hands.ids)))
        dep,known=collision_values(v[:,:,ids],data)
        dep=add_swept_depth(dep,v[:,:,ids],data)
        collision=dep.amax(-1)
        floor=torch.relu(-v[...,1].amin(-1)) # fixed world-Y origin
        contact=((palm-target).square().sum(-1)*active).sum(-1)/active.sum(-1).clamp_min(1)
        foot_error=((foot-anchors).square().sum(-1)*weight).sum(-1)/weight.sum(-1).clamp_min(1)
        selfdep=self_collision(n).amax(-1)
        normal=palm_frames(n)[...,2]*model.palm_normal_sign[None,None,:,None]
        orient=((1+(normal*data['contact_normals'].squeeze(2)).sum(-1)).square()*active).sum(-1)/active.sum(-1).clamp_min(1)
        pair=active[:,1:]*active[:,:-1]
        track_pair=(((palm[:,1:]-palm[:,:-1])-(target[:,1:]-target[:,:-1])).square().sum(-1)*pair).sum(-1)/pair.sum(-1).clamp_min(1)
        tracking=track_pair.sum()
        track_frame=torch.cat((track_pair,torch.zeros_like(frame[:,-1:])),1)
        smooth=((candidate[:,1:,322:325]-candidate[:,:-1,322:325]-(reference[:,1:,322:325]-reference[:,:-1,322:325])).square().sum(-1)*frame[:,1:]*frame[:,:-1]).sum()
        if phase=='body':
            bodydep,_=collision_values(v[:,:,model.object_penetration_vertices],data)
            objective=((120*foot_error+80*bodydep.amax(-1)+1000*floor.square()+40*selfdep)*frame).sum()+5*smooth
        else:
            objective=((80*contact+120*foot_error+80*collision+1000*floor.square()+40*selfdep+.05*orient)*frame).sum()+3*tracking+5*smooth
        return objective,dict(contact=contact,foot=foot_error,collision=collision,floor=floor,selfcollision=selfdep,orientation=orient,tracking=track_frame),v,n
    with torch.no_grad():
        _,metrics,v,n=measure(best);initial={k:z.clone() for k,z in metrics.items()}
        initial_palms=model.sparse_hands.palms(v[:,:,model.sparse_hands.ids])
        initial_palm_error=float(((initial_palms-target).norm(dim=-1)*active).sum()/active.sum().clamp_min(1))
        model.last_grounding_metrics={'raw_'+k:float(vv) for k,vv in model.ground_metrics(v,data).items()}
    for _ in range(model.closed_loop_passes):
        working=best.clone();working_metrics={k:z.clone() for k,z in metrics.items()}
        for phase in ('body','hand'):
            reference_phase=working.clone();base=model.rotations(reference_phase)
            delta=torch.zeros_like(base[...,0]);translation=torch.zeros_like(best[...,322:325])
            scale=torch.zeros(52,device=x.device)
            if phase=='body':scale[:12]=1.;scale[[3,6,9]]=.2
            else:scale=model.contact_joint_scales.clone();scale[22:]=.5
            for iteration in range(model.closed_loop_iterations):
                with torch.enable_grad():
                    angle=delta.detach().requires_grad_();shift=translation.detach().requires_grad_()
                    candidate=reference_phase.clone()
                    candidate[...,:312]=matrix_to_rotation_6d(axis_angle_to_matrix(angle*scale[None,None,:,None])@base).flatten(-2)
                    candidate[...,322:325]+=shift*(1. if phase=='body' else 0.)
                    obj,_,_,_=measure(candidate,phase)
                    obj+=.3*angle.square().sum()+20*shift.square().sum()
                    ga,gs=torch.autograd.grad(obj,(angle,shift))
                    delta=model.limit_vectors(angle.detach()-model.limit_vectors(.001*ga,math.radians(2)),math.radians(12))
                    translation=model.limit_vectors(shift.detach()-model.limit_vectors(.001*gs,.005),.05)
                with torch.no_grad():
                    candidate=reference_phase.clone()
                    candidate[...,:312]=matrix_to_rotation_6d(axis_angle_to_matrix(delta*scale[None,None,:,None])@base).flatten(-2)
                    candidate[...,322:325]+=translation*(1. if phase=='body' else 0.)
                    _,trial,_,_=measure(candidate)
                    # A body proposal can temporarily lose hand contact; the
                    # subsequent hand stage must repair it before the complete
                    # cycle is committed. No hand objective updates root/legs.
                    admissible=torch.ones(len(x),device=x.device,dtype=torch.bool)
                    for key in ('collision','floor','selfcollision'):
                        ceiling=torch.maximum(metrics[key],torch.full_like(metrics[key],.002))
                        admissible&=((trial[key]-ceiling)*frame).amax(1)<=1e-6
                    protected=('foot',) if phase=='body' else ('foot','contact','orientation','tracking')
                    for key in protected:
                        admissible&=((trial[key]-working_metrics[key])*frame).sum(1)<=1e-7
                    objective_keys=('foot','collision','floor','selfcollision') if phase=='body' else ('contact','collision','orientation','tracking')
                    improved=sum((trial[k]*frame).sum(1) for k in objective_keys)<sum((working_metrics[k]*frame).sum(1) for k in objective_keys)
                    accept=admissible&improved
                    if getattr(model,'debug_closed_loop',False):
                        model.closed_loop_trace.append({'phase':phase,'iteration':iteration,'accepted':accept.tolist(),'metrics':{k:float(z.sum()) for k,z in trial.items()},'reference':{k:float(z.sum()) for k,z in working_metrics.items()}})
                    working=torch.where(accept[:,None,None],candidate,working)
                    working_metrics={k:torch.where(accept[:,None],trial[k],working_metrics[k]) for k in metrics}
        with torch.no_grad():
            acceptable=torch.ones(len(x),device=x.device,dtype=torch.bool)
            for key in ('contact','foot','orientation','tracking'):
                acceptable&=((working_metrics[key]-metrics[key])*frame).sum(1)<=1e-7
            for key in ('collision','floor','selfcollision'):
                acceptable&=((working_metrics[key]-torch.maximum(metrics[key],torch.full_like(metrics[key],.002)))*frame).amax(1)<=1e-6
            best=torch.where(acceptable[:,None,None],working,best)
            metrics={k:torch.where(acceptable[:,None],working_metrics[k],metrics[k]) for k in metrics}
    with torch.no_grad():
        _,metrics,v,n=measure(best)
        _,aux=model._decode_smpl(best);best[...,325:]=aux.flatten(-2)
        model.last_grounding_metrics.update({'final_'+k:float(vv) for k,vv in model.ground_metrics(v,data).items()})
        palm=model.sparse_hands.palms(v[:,:,model.sparse_hands.ids]);errors=(palm-target).norm(dim=-1)
        model.last_hand_metrics={'contact_before_final_ik_m':initial_palm_error,
            'contact_after_final_ik_m':float((errors*active).sum()/active.sum().clamp_min(1)),
            'contact_valid_hand_frames':int(active.sum()),'contact_within_2cm_rate':float(((errors<.02)*active).sum()/active.sum().clamp_min(1))}
        maximum=lambda value:torch.where(frame>.5,value,0.).amax(1)
        accepted=(maximum(metrics['collision'])<.005)&(maximum(metrics['floor'])<.005)&(maximum(metrics['selfcollision'])<.01)
        accepted&=(torch.where(active>.5,errors,0.).flatten(1).amax(1)<.05)
        accepted&=(maximum(metrics['foot']).sqrt()<.02)
        accepted&=(maximum(metrics['orientation'])<.5)
        # Unresolved upright/support violations are visible in acceptance.
        torso=F.normalize(n[:,:,12]-n[:,:,0],dim=-1)
        accepted&=(torch.where(frame>.5,torso[...,1],1.).amin(1)>.5)
        root_up=model.rotations(best)[:,:,0,1,1]
        accepted&=(torch.where(frame>.5,root_up,1.).amin(1)>.5)
        foot_height=torch.minimum(v[:,:,model.left_foot_vertices,1].amin(-1),v[:,:,model.right_foot_vertices,1].amin(-1))
        accepted&=(torch.where(frame>.5,foot_height.abs(),0.).amax(1)<.03)
        feet=world_points(n,data)[:,:,60:66]
        near=(feet[...,1].abs()<.02)
        contact_pair=near[:,1:]&near[:,:-1]&(frame[:,1:]*frame[:,:-1]>.5)[...,None]
        speed=((feet[:,1:]-feet[:,:-1])*model.motion_fps)[...,[0,2]].norm(dim=-1)
        support_speed=torch.where(contact_pair,speed,float('inf')).amin(-1)
        valid_pair=frame[:,1:]*frame[:,:-1]>.5
        sliding=(support_speed>.2)&valid_pair
        accepted&=~sliding.any(1)
        from mix.motion.gait.mesh_collision_audit import exact_collision_audit
        audit=exact_collision_audit(v,data,model.sparse_hands.ids)
        if audit['exact_checked']:
            for b,row in enumerate(audit['exact_per_sequence']):
                accepted[b]&=(row['depth']<.005 and row['uncertain']==0)
        else:
            accepted[:]=False
        model.last_closed_loop_metrics={'quality_pass_rate':float(accepted.float().mean()),'stance_frames':int(support.any(-1).sum()),'sliding_pair_rate':float(sliding.sum()/valid_pair.sum().clamp_min(1)),
            'exact_checked_rate':float(audit['exact_checked']),
            'exact_collision_max_m':float(audit['exact_collision_max_m'] or 0.),
            'uncertain_near_vertices':float(audit['uncertain_near_vertices'] or 0.),
            'collision_max_m':float(maximum(metrics['collision']).max()),'floor_max_m':float(maximum(metrics['floor']).max()),
            'selfcollision_max_m':float(maximum(metrics['selfcollision']).max()),'unresolved_sequences':int((~accepted).sum())}
    return best.detach()
