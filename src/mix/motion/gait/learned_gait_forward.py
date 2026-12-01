from dataclasses import dataclass

import torch

import torch.nn.functional as F

from mix.motion.gait import learned_gait as g

from mix.motion.gait.root_step_stance import points,intervals

from mix.motion.gait.root_step_body_frame import canonical

from mix.motion.gait.pelvis_relative_legs import leg_native

from mix.motion.gait.locomotion import world_points

@dataclass(frozen=True)
class Settings(g.Settings):
    execution_weight:float=1.
    activity_weight:float=1.
    jitter_weight:float=1.
    forward_weight:float=3.
    anchor_weight:float=1.
    transition_weight:float=.5
    sampling_high_order_weight:float=8.
    takeoff_release:float=0.
    teach_takeoff_release:bool=False
    full_swing_support_release:bool=False
    root_leg_coupled:bool=False
    root_foot_pacing:bool=False
    pacing_sampling_rotation:bool=True
    pacing_weight:float=1.
    root_progress_weight:float=0.
    ankle_rotation_weight:float=.5
    physical_rotation_weight:float=1.
    pacing_endpoint_weight:float=0.
    cycle_stability:bool=False
    # The matched pilot found that adding this nonlinear angular cost to the
    # flow sampler's Euler guidance amplified raw jitter. Keep training and
    # final geometry refinement separate from that optional sampling route.
    cycle_sampling_rotation:bool=False
    cycle_hover_weight:float=4.
    cycle_alternation_weight:float=4.
    cycle_jerk_weight:float=4.
    max_swing_seconds:float=1.2
    stability_pre_refine:bool=False
    stability_window:int=9

    def __post_init__(self):
        super().__post_init__()
        if self.takeoff_release>1:raise ValueError('Takeoff release must be in [0,1]')
        if self.root_leg_coupled and self.alignment_band!=0:
            raise ValueError('Coupled root/legs must share the original GT clock (alignment_band=0)')
        if self.root_foot_pacing and (self.root_leg_coupled or self.alignment_band!=0):
            raise ValueError('Horizontal pacing needs a shared clock and leg-only height losses')
        if self.stability_window<5 or self.stability_window%2!=1 or self.max_swing_seconds<=0:
            raise ValueError('Invalid cycle stability duration/window')

def motion_scope(model,x):
    """Gait may update pelvis SE(3) plus legs; shape and upper pose stay fixed."""
    from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS
    mask=torch.zeros(x.shape[-1],dtype=torch.bool,device=x.device)
    for j in LEG_ROTATIONS:mask[j*6:(j+1)*6]=True
    if model.learned_gait_settings.root_leg_coupled:
        mask[:6]=True
        start=model.pose_dim+model.shape_dim
        mask[start:start+model.trans_dim]=True
    return mask

def gait_native(model,x):
    if not model.learned_gait_settings.root_leg_coupled:return leg_native(model,x)
    from utils.body import native_from_motion
    mask=motion_scope(model,x).to(x)
    scoped=x.detach()+(x-x.detach())*mask
    return native_from_motion(model,scoped,vertices=False)[1]

def body_coordinates(world,root_rotation,coupled=False):
    # Differentiate BOTH the moving points and their moving frame. Detaching
    # the frame while enabling root rotation creates a false articulation force.
    if coupled:return torch.einsum('tji,tnj->tni',root_rotation,world-world[:,:1])
    return canonical(world,root_rotation)

def fourth_residual(x):
    """Zero on constant, linear, quadratic and cubic smooth trajectories."""
    return (x[:-4]-4*x[1:-3]+6*x[2:-2]-4*x[3:-1]+x[4:])/16

def high_order_loss(x,teacher=None,scale=.005):
    if len(x)<5:return x.sum()*0
    residual=fourth_residual(x)
    tolerance=x.new_tensor(.001)
    if teacher is not None and len(teacher)>=5:
        tolerance=torch.quantile(fourth_residual(teacher.detach()).abs(),.95,dim=0).clamp_min(.001)
    return g.robust(F.relu(residual.abs()-tolerance),scale).mean()

def transition_loss(probability,labels):
    """Match actual per-side state changes at several lags, not a fixed clock.

    A whole clip assigned left-up/right-down has no transitions and is exposed.
    Standing teacher clips have zero change demand, however long they last.
    """
    teacher=F.one_hot(labels,3).to(probability).detach()
    hard=F.one_hot(probability.argmax(-1),3).to(probability)
    straight=hard+probability-probability.detach()
    result=probability.sum()*0;count=0
    for lag in (1,3,6):
        if len(probability)<=lag:continue
        def matrix(p):return torch.einsum('tsi,tsj->sij',p[:-lag],p[lag:])
        expected=matrix(teacher)
        offdiag=(1-torch.eye(3,device=probability.device))[None]
        # Count off-diagonal transitions. No upper bound on stance duration.
        for p,weight in ((straight,1.),(probability,.25)):
            difference=(matrix(p)-expected)*offdiag
            result=result+weight*g.robust(difference,3.).mean()
        count+=1
    return result/max(count,1)

def prediction_terms(plan,gt,fps,s):
    loss,target,path=g.prediction_terms(plan,gt,fps,s)
    loss=loss+s.transition_weight*transition_loss(plan['state'],g.state_labels(gt['heights'],fps))
    return loss,target,path

def _mean(value,mask):
    while value.ndim>mask.ndim:value=value.mean(-1)
    return (value*mask).sum()/mask.sum().clamp_min(1)

def grounding_height(height,phase):
    """Use designated stance feet; retain whole-body grounding if both swing."""
    support=(phase==0).detach()
    stance=height.masked_fill(~support,float('inf')).amin(-1)
    return torch.where(support.any(-1),stance,height.amin(-1))

def forward_lift_terms(local,teacher,world,gt_world,labels,floor):
    """Both legs share one monotone correspondence; all valid frames count.

    Swing trajectory follows GT pelvis-frame knee/ankle/foot YZ. Lower bounds
    use each marker independently so a high heel cannot hide a grounded toe.
    Stance XZ is world-fixed elsewhere, never dragged forward with the pelvis.
    """
    p=points(local);ref=points(teacher.detach())
    swing=(labels!=0).to(local)
    # Ordered canonical coordinates include actual stride, unlike bone angles.
    chain=[]
    for side,ids in enumerate(((4,7,60,61,62),(5,8,63,64,65))):
        delta=local[:,list(ids)]-teacher[:,list(ids)].detach()
        weights=local.new_tensor([1.,1.,.25,.25,1.])
        yz=g.robust(delta[...,[1,2]],.04)+.2*(delta[...,[1,2]]/.08).square()
        xyz=g.robust(delta,.04)
        # Vertical teaching includes support. Forward teaching releases support
        # except for a weak shape reference, avoiding stance-vs-root conflicts.
        trajectory=(yz.mean(-1)*weights).sum(-1)/weights.sum()
        chain.append(_mean(trajectory,.1+.9*swing[:,side])+.2*xyz[...,0].mean())
    chain=torch.stack(chain).mean()
    actual_h=points(world)[...,1]-floor;target_h=points(gt_world.detach())[...,1]-floor
    marker_weights=local.new_tensor([.25,.25,1.,.5])
    deficit=F.relu(target_h-actual_h-.005)
    # Every target frame participates; no peak/window-completion shutdown.
    clearance=(g.robust(deficit,.035)+.25*(deficit/.06).square())*marker_weights
    clearance=_mean(clearance,swing)
    # Phase-independent amplitude lower bounds expose vertical-only stepping.
    ids=[4,5,7,8,60,61,62,63,64,65]
    span=lambda v:torch.quantile(v,.95,dim=0)-torch.quantile(v,.05,dim=0)
    expected=span(teacher[:,ids].detach());actual=span(local[:,ids])
    amplitude=(F.relu(.8*expected[...,1:3]-actual[...,1:3])/.06).square().mean()
    progress=local.sum()*0;progress_count=0
    for side in (0,1):
        for a,z in intervals(swing[:,side]):
            if z<=a:continue
            actual=p[a:z+1,side,:,[1,2]]-p[a,side,:,[1,2]].detach()
            desired=ref[a:z+1,side,:,[1,2]]-ref[a,side,:,[1,2]]
            # Advance through the whole swing, not just one high peak or the
            # apparent backward foot motion caused by an advancing pelvis.
            progress=progress+(g.robust(actual-desired,.04)+.2*((actual-desired)/.08).square()).mean()*(z-a+1)
            progress_count+=z-a+1
    progress=progress/max(progress_count,1)
    # Match smooth forward velocity, not zero velocity; direction can follow
    # recorded turning/backward gait rather than imposing world +Z.
    velocity=local.sum()*0
    if len(local)>1:
        a=torch.diff(g.smooth(p[...,2]),dim=0)*30
        b=torch.diff(g.smooth(ref[...,2]),dim=0)*30
        pair=torch.maximum(swing[1:],swing[:-1])
        velocity=_mean(g.robust(a-b,.5),pair)
    return dict(chain_forward_up=chain,individual_clearance=clearance,
                stride_amplitude=amplitude,swing_progress=progress,forward_velocity=velocity)

def stance_terms(world,gt_world,labels,floor,fps):
    p=points(world);support=(labels==0).to(p)
    zero=p.sum()*0;anchor=zero;count=0
    for side in (0,1):
        for a,z in intervals(support[:,side]):
            if z<=a:continue
            # Detach the original world anchor, not the candidate trajectory.
            delta=p[a:z+1,side,:,:][...,[0,2]]-p[a,side,:,:][...,[0,2]].detach()
            anchor=anchor+g.robust(delta,.025).mean()*(z-a+1);count+=z-a+1
    anchor=anchor/max(count,1)
    baseline=g.marker_baseline(points(gt_world.detach())[...,1]-floor)
    # Support heel/toes must land; swing frames receive exactly zero gradient.
    height=F.relu(p[:,:,:3,1]-floor-baseline[None,:,:3]-.005)
    land=_mean(g.robust(height,.02),support)
    speed=zero
    if len(p)>1:
        pair=support[1:]*support[:-1]
        speed=_mean(g.robust(torch.diff(p,dim=0)[...,[0,2]]*fps,.12),pair)
    return dict(anchor=anchor,support_land=land,support_speed=speed)

def physical_diagnostics(world,floor,fps,phase=None,local=None,takeoff_release=0.,teacher_requested=False,full_swing_support_release=False):
    d=g.physical_diagnostics(world,floor,fps)
    p=points(world);h=p[:,:,:3,1]-floor
    # Marker-specific contact: a grounded toe must not freeze the elevated heel
    # and anatomical ankle as if all four points were planted.
    grounded=(h<=.025).detach()
    if full_swing_support_release:
        if phase is None or phase.shape != h.shape[:2]:
            raise ValueError('Full swing release requires one categorical state per foot/frame')
        support=(phase==0).detach()
        # The designated stance foot carries the grounding requirement. Do not
        # pull the swing foot down merely because it is currently the lower one.
        mean_height=h.mean(-1)
        # Both-air predictions retain the separate no-whole-body-hover safety.
        ground_height=grounding_height(mean_height,phase)
        d['floating']=g.robust(F.relu(ground_height-.025),.03).mean()
    if len(world)>1:
        pair=grounded[1:]&grounded[:-1]
        v=torch.diff(p[:,:,:3],dim=0)[...,[0,2]]*fps
        weight=torch.ones_like(pair,dtype=world.dtype)
        if full_swing_support_release:
            # Both endpoints must belong to stance: no boundary-frame leak,
            # no residual 15%, and no prerequisite of already lifting upward.
            keep=support[1:]&support[:-1]
            weight=keep[...,None].expand_as(pair).to(world)
            d['takeoff_release_fraction']=((1-weight)*pair).sum()/pair.sum().clamp_min(1)
        elif takeoff_release:
            # Release only measured upward articulation during a rising state.
            # Body translation/tilt is removed from this gate by the caller.
            rel=points(local if local is not None else world-world[:,:1])[:,:,:3,1]
            up=torch.diff(g.smooth(rel),dim=0)*fps
            rising=((phase[1:]==1)|(phase[:-1]==1)) if phase is not None else torch.zeros_like(pair[...,0])
            release=((up-.02)/.08).clamp(0,1).detach()*rising[...,None]
            if teacher_requested:
                # In training the aligned teacher requests a launch. Requiring
                # already-successful lift here would reinstate the old trap.
                # Inference never sets this: reporting "rise" alone is not
                # enough to evade its measured sliding check.
                release=rising[...,None].expand_as(release).to(release)
            weight=weight-takeoff_release*release
            d['takeoff_release_fraction']=(release*pair).sum()/pair.sum().clamp_min(1)
        # Normalize by actual contact count, not the reduced weights: otherwise
        # a uniformly released swing would silently regain the original force.
        d['slip']=_mean(g.robust(v,.1)*weight[...,None],pair)
    # Close the phase-switch gap with a derivative that does not penalize a
    # smooth swing arc. Applied across transitions, never across invalid frames.
    d['continuous_jitter']=high_order_loss(p)
    return d

def losses(model,x,data,t,target_native):
    if getattr(model,'event_book_enabled',False):
        from mix.motion.gait.event_book import losses as book_losses
        return book_losses(model,x,data,t,target_native)
    if getattr(model, 'step_gt_enabled', False):
        from mix.motion.gait.step_gt import losses as step_losses
        return step_losses(model,x,data,t,target_native)
    from mix.motion.gait.toe_heel_integrated import segments
    from mix.motion.gait.joint_gait import retime
    s=model.learned_gait_settings
    w=world_points(gait_native(model,x),data);gt=world_points(target_native.detach(),data).detach()
    axes=data.get('motion_frame',data['obj_pose'])[...,:3,:3].detach()
    root_rotation=model.rotations(x)[:,:,0]
    r=axes@(root_rotation if s.root_leg_coupled else root_rotation.detach())
    gr=axes@model.rotations(model._encode_motion(data))[:,:,0].detach()
    floor=torch.as_tensor(data.get('ground_height',model.ground_height),device=x.device,dtype=x.dtype)
    floor=torch.broadcast_to(floor.reshape(-1,1) if floor.ndim==1 else floor,x.shape[:2])
    sums={k:x.sum()*0 for k in g.NAMES};count=0;time=model.time_weight(t)
    if s.root_foot_pacing or s.cycle_stability:
        from mix.motion.gait import root_foot_pacing as pacing
        horizontal=pacing.horizontal_root(model,x,data,w)
        rotations=model.rotations(x)
        gt_rotations=model.rotations(model._encode_motion(data)).detach()
    for b,a,z in segments(data['frame_valid']):
        world=w[b,a:z];truth=gt[b,a:z];rr=r[b,a:z];grot=gr[b,a:z];ground=floor[b,a]
        plan={k:v[b,a:z] for k,v in model.last_gait_plan.items()}
        pd=g.descriptors(world,rr,ground);td=g.descriptors(truth,grot,ground)
        teach,target,path=prediction_terms(plan,td,model.motion_fps,s)
        labels=target['state_labels'];local=body_coordinates(world,rr,s.root_leg_coupled)
        teacher=retime(canonical(truth,grot),path).detach();aligned_world=retime(truth,path).detach()
        # An untrained head must not command the wrong foot to stay grounded.
        # Teacher states share the predicted common timing alignment; no timer.
        actual_log=g.state_log_probabilities(pd['heights'],model.motion_fps,g.marker_baseline(td['heights']))
        execute=-(F.one_hot(labels,3).to(x)*actual_log).sum(-1).mean()
        edges=((1,4),(4,7),(7,10),(2,5),(5,8),(8,11))
        morphology=torch.stack([(F.normalize(local[:,v]-local[:,u],dim=-1)-F.normalize(teacher[:,v]-teacher[:,u],dim=-1)).square().mean() for u,v in edges]).mean()
        forward=forward_lift_terms(local,teacher,world,aligned_world,labels,ground)
        morphology=morphology+s.forward_weight*(forward['chain_forward_up']+forward['individual_clearance']+forward['stride_amplitude']+forward['swing_progress']+.15*forward['forward_velocity'])
        stance=stance_terms(world,aligned_world,labels,ground,model.motion_fps)
        physical=physical_diagnostics(world,ground,model.motion_fps,phase=labels,local=local,takeoff_release=s.takeoff_release,teacher_requested=s.teach_takeoff_release,full_swing_support_release=s.full_swing_support_release)
        support=physical['slip']+physical['floor']+physical['floating']+.25*physical['pitch']+s.anchor_weight*(stance['anchor']+stance['support_land']+.25*stance['support_speed'])
        movement=g.activity(pd['heights'],td['heights'])+s.occupancy_weight*g.occupancy_loss(actual_log.exp(),g.state_labels(td['heights'],model.motion_fps),s.occupancy_tolerance)
        # A whole-body tilt cannot replace root-neutral articulation.
        movement=movement+.5*g.activity(points(local)[...,1],points(canonical(truth,grot))[...,1])
        chain_ids=[4,5,7,8,60,61,62,63,64,65]
        jitter=high_order_loss(world[:,chain_ids],truth[:,chain_ids])+high_order_loss(local[:,chain_ids],canonical(truth,grot)[:,chain_ids])
        if s.root_foot_pacing:
            actual_root=horizontal[b,a:z]
            joint_pace,_=pacing.coordination(actual_root,local,truth[:,0],teacher,grot,labels)
            planner_pace,_=pacing.coordination(model.last_motion_plan['position'][b,a:z],local.detach(),truth[:,0],teacher,grot,labels)
            completion=pacing.travel_completion(actual_root,truth[:,0],labels)
            planner_completion=pacing.travel_completion(model.last_motion_plan['position'][b,a:z],truth[:,0],labels)
            movement=movement+s.pacing_weight*(joint_pace+.5*planner_pace+.25*pacing.coordinated_stance(actual_root,world,labels,model.motion_fps)+s.pacing_endpoint_weight*(completion+.5*planner_completion))
            if s.root_progress_weight:
                movement=movement+s.root_progress_weight*pacing.root_progress_cost(actual_root,local,truth[:,0],teacher,grot)
        if s.root_foot_pacing or s.cycle_stability:
            morphology=morphology+s.ankle_rotation_weight*pacing.ankle_reference(rotations[b,a:z],gt_rotations[b,a:z],labels)
            jitter=jitter+s.physical_rotation_weight*pacing.rotation_jitter(rotations[b,a:z,list(pacing.ROTATION_IDS)],gt_rotations[b,a:z,list(pacing.ROTATION_IDS)])
        if s.cycle_stability:
            from mix.motion.gait import gait_cycle_stability as cycle
            c=cycle.training_terms(world,truth,ground,model.motion_fps,s.max_swing_seconds)
            support=support+s.cycle_hover_weight*c['hover']
            movement=movement+s.cycle_alternation_weight*c['alternation']
            jitter=jitter+s.cycle_jerk_weight*c['jerk']
        values=(teach,execute,morphology,support,movement,jitter)
        weights=(s.prediction_weight,s.execution_weight,s.morphology_weight,s.support_weight,s.activity_weight,s.jitter_weight)
        for key,value,weight in zip(g.NAMES,values,weights):sums[key]+=value*weight*(z-a)*(1 if key=='gait_prediction' else time[b])
        count+=z-a
    return {key+'_loss':value/max(count,1) for key,value in sums.items()}

def sampling_loss(model,x,frame):
    if getattr(model, 'step_gt_enabled', False):
        from mix.motion.gait.step_gt import sampling_loss as step_sampling_loss
        return step_sampling_loss(model,x,frame)
    # Fourth-order continuity for all leg rotations, without a zero-velocity
    # objective. Upper/root first differences remain on the existing path.
    from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS
    if x.shape[1]<5:return x.sum()*0
    ids=[6*j+i for j in LEG_ROTATIONS for i in range(6)]
    q=x[:,:,ids].transpose(0,1)
    residual=fourth_residual(q).transpose(0,1)
    valid=frame[:,:-4]*frame[:,1:-3]*frame[:,2:-2]*frame[:,3:-1]*frame[:,4:]
    result=(residual.square().sum(-1)*valid).sum()/valid.sum().clamp_min(1)*model.learned_gait_settings.sampling_high_order_weight
    if (model.learned_gait_settings.root_foot_pacing and model.learned_gait_settings.pacing_sampling_rotation) or (model.learned_gait_settings.cycle_stability and model.learned_gait_settings.cycle_sampling_rotation):
        from mix.motion.gait import root_foot_pacing as pacing
        from mix.motion.gait.toe_heel_integrated import segments
        # Sampling receives normalized diffusion/flow coordinates, whereas
        # training and final refinement receive decoded motion parameters.
        decoded=model._decode_motion(x,frame_valid=frame)
        rotations=model.rotations(decoded);total=x.sum()*0;count=0
        for b,a,z in segments(frame):
            total=total+pacing.rotation_jitter(rotations[b,a:z,list(pacing.ROTATION_IDS)])*(z-a);count+=z-a
        result=result+model.learned_gait_settings.physical_rotation_weight*total/max(count,1)
    return result
