"""Root-driven alternating support/swing targets; experimental training only.

Targets are detached procedural pseudo-supervision, not measured contact labels.
Root/shape/upper outputs receive no direct gradient. No inference foot projection.
"""
from dataclasses import dataclass, asdict
import numpy as np
import torch
import torch.nn.functional as F
from mix.motion.gait import toe_heel_integrated as old

VERSION='root_step_v1'
NAMES=('step_foot_trajectory','step_toe_pitch','step_chain_coordination','step_chain_rotation',
       'step_ground_contact','step_foot_separation')
@dataclass(frozen=True)
class Settings:
    min_duration_s:float=.35
    max_duration_s:float=.75
    handoff_wait_s:float=.15
    handoff_blend:float=.18
    travel_trigger_m:float=.045
    step_leg_ratio:float=.30
    reach_leg_ratio:float=.65
    clearance_min_m:float=.025
    clearance_max_m:float=.060
    landing_height_m:float=.035
    landing_distance_m:float=.035
    landing_speed_mps:float=.35
    toe_pitch_tolerance_m:float=.015
    # These are zero for the archived v1 pilot.  The grounded v2 config turns
    # them on explicitly so old experiments remain reproducible.
    full_foot_support:bool=False
    swing_toe_clearance_m:float=0.0
    support_heel_tolerance_m:float=0.0
    foot_ground_tolerance_m:float=.012
    foot_separation_margin_m:float=0.0
    phase_consistent_v3:bool=False
    landing_hold_frames:int=3
    swing_overshoot_m:float=.015
    contact_geometry_v3:bool=False


def init(model,config):
    model.root_step_settings=Settings(**getattr(config,'root_step_settings',{}))
    model.root_step_loss_scale=float(getattr(config,'root_step_loss_scale',1.))
    model.root_step_grounded_v2=bool(getattr(config,'root_step_grounded_v2',False))
    if getattr(config,'toe_heel_objective_version',None)=='root_step_v5':
        from mix.motion.gait.root_step_lift import Settings as LiftSettings
        model.root_lift_settings=LiftSettings(**getattr(config,'root_lift_settings',{}))
        from mix.motion.gait.root_step_stance import Settings as StanceSettings
        model.root_stance_settings=StanceSettings(**getattr(config,'root_stance_settings',{}))
    default_weight = 4.0 if getattr(config, 'toe_heel_objective_version', VERSION) in ('root_step_v2','root_step_v3','root_step_v4','root_step_v5') else 0.0
    model.step_ground_contact_weight=float(getattr(config,'step_ground_contact_weight',default_weight))
    model.step_foot_separation_weight=float(getattr(config,'step_foot_separation_weight',default_weight))
    assert 0<model.root_step_loss_scale<=1
    s=model.root_step_settings
    assert 0<s.min_duration_s<s.max_duration_s and 0<s.handoff_blend<.5
    assert 0<s.clearance_min_m<s.clearance_max_m and s.handoff_wait_s>0
    from mix.motion.gait import joint_gait
    from mix.motion.gait import travel_gait
    from mix.motion.gait import toe_heel_gait
    retired=set(joint_gait.LOSS_NAMES+travel_gait.LOSS_NAMES+toe_heel_gait.LOSS_NAMES)
    model.locomotion_loss_names=tuple(n for n in model.locomotion_loss_names if n not in retired)+NAMES


def _smooth_np(x,n=5):
    return np.stack([np.convolve(np.pad(x[:,k],(n//2,n//2),mode='edge'),np.ones(n)/n,mode='valid') for k in range(x.shape[1])],-1)


@torch.no_grad()
def plan(world,floor=0.,fps=30.,settings=None):
    """One planned support is fixed until handoff; delays cannot freeze phases.

    Early handoff needs actual nearby, low, slow foot. A failed landing gets a
    bounded wait and is explicitly counted as a timeout, never as a real step.
    """
    s=settings or Settings()
    if s.phase_consistent_v3:
        from mix.motion.gait.root_step_phased import plan as phased_plan
        return phased_plan(world,floor,fps,s)
    w=world.detach().cpu().numpy();n=len(w)
    floor=float(torch.as_tensor(floor).flatten()[0])
    root=_smooth_np(w[:,0][:,[0,2]])
    lat=_smooth_np((w[:,2]-w[:,1])[:,[0,2]])
    lat/=np.maximum(np.linalg.norm(lat,axis=-1,keepdims=True),1e-6)
    forward=np.stack((-lat[:,1],lat[:,0]),-1)
    leg=float(np.clip(np.mean(np.linalg.norm(w[:,[1,2]]-w[:,[4,5]],axis=-1)+np.linalg.norm(w[:,[4,5]]-w[:,[7,8]],axis=-1)),.45,1.2))
    width=float(np.clip(np.mean(np.linalg.norm(w[:,2]-w[:,1],axis=-1))*.5+.015,.07,.15))
    footlen=float(np.clip(np.median(np.linalg.norm(w[:,[60,63]]-w[:,[62,65]],axis=-1)),.12,.24))
    toe=np.stack((w[:,[60,61]].mean(1),w[:,[63,64]].mean(1)),1)
    speed=np.concatenate((np.zeros((1,2)),np.linalg.norm(np.diff(toe,axis=0),axis=-1)*fps),0)
    anchor=np.stack((root[0]-lat[0]*width+forward[0]*.05,root[0]+lat[0]*width+forward[0]*.05))
    desired=np.zeros((n,2,2,3),np.float32);support=np.ones((n,2),np.float32)
    phase=np.zeros((n,2),np.float32);swing_mask=np.zeros((n,2),bool);yaw=np.tile(forward[0],(2,1));events=[]
    t=0;side=0;nominal=max(4,round(s.max_duration_s*fps));wait=round(s.handoff_wait_s*fps)
    while t<n:
        future=min(n-1,t+nominal)
        net=np.linalg.norm(root[future]-root[t])
        if net<s.travel_trigger_m or future-t<round(s.min_duration_s*fps):
            end=min(t+1,n)
            for h in range(2):
                desired[t,h,0,[0,2]]=anchor[h];desired[t,h,1,[0,2]]=anchor[h]-yaw[h]*footlen
            desired[t,:,:,1]=floor+.005
            if t:phase[t]=phase[t-1]
            t=end;continue
        dist=np.linalg.norm(root[t:future+1]-root[t],axis=-1)
        crossing=np.where(dist>=leg*s.step_leg_ratio)[0]
        duration=int(crossing[0]) if len(crossing) else nominal
        duration=int(np.clip(duration,round(s.min_duration_s*fps),nominal));end=min(n-1,t+duration)
        target=root[end]+lat[end]*width*(-1 if side==0 else 1)+forward[end]*.05
        offset=target-anchor[1-side];norm=np.linalg.norm(offset);cap=s.reach_leg_ratio*leg
        clipped=norm>cap
        if clipped:target=anchor[1-side]+offset*cap/norm
        stride=np.linalg.norm(target-anchor[side]);clearance=float(np.clip(.02+.12*stride,s.clearance_min_m,s.clearance_max_m))
        start=anchor[side].copy();stop=end;confirmed=False
        for k in range(max(t+1,end-round(duration*s.handoff_blend)),min(n-1,end+wait)+1):
            landed=(toe[k,side,1]-floor<=s.landing_height_m and abs(toe[k,side,1]-floor)<=s.landing_height_m and np.linalg.norm(toe[k,side,[0,2]]-target)<=s.landing_distance_m and speed[k,side]<=s.landing_speed_mps)
            if landed:stop=max(k,end-round(duration*s.handoff_blend));confirmed=True;break
        if not confirmed:stop=min(n-1,end+wait)
        for k in range(t,stop+1):
            u=float(np.clip((k-t)/max(end-t,1),0,1));ease=u*u*(3-2*u)
            moving=(1-ease)*start+ease*target
            direction=(1-ease)*yaw[side]+ease*forward[end];direction/=max(np.linalg.norm(direction),1e-6)
            for h in range(2):
                p=moving if h==side else anchor[h];f=direction if h==side else yaw[h]
                desired[k,h,0,[0,2]]=p;desired[k,h,1,[0,2]]=p-f*footlen
                desired[k,h,:,1]=floor+.005+(clearance*np.sin(np.pi*u)**2 if h==side else 0)
            phase[k,side]=u
            phase[k,1-side]=1-u
            swing_mask[k,side]=True
            support[k,side]=max(0.,(u-(1-s.handoff_blend))/s.handoff_blend)
            support[k,1-side]=1.-.5*support[k,side]
        events.append(dict(start=t,nominal_end=end,end=stop,side=side,confirmed=bool(confirmed),timeout=not confirmed,reach_clipped=bool(clipped),stride_m=float(stride),clearance_m=clearance))
        anchor[side]=target;yaw[side]=forward[end];t=stop+1;side=1-side
    return dict(positions=world.new_tensor(desired),support=world.new_tensor(support),phase=world.new_tensor(phase),swing_mask=torch.as_tensor(swing_mask,device=world.device),events=events,leg_m=leg)


def phase_reference(gt,rotation,planned):
    """Retiming real within-leg articulation to planned swing; no GT frame mask.

    Select a representative heel rise/return from this GT clip per leg. This
    selects a morphology example only; every planned valid frame is supervised.
    No-cycle clips use their nearest neutral posture and are reported separately.
    """
    from scipy.signal import find_peaks
    from mix.motion.gait.joint_gait import retime
    refs=[];rots=[];found=[]
    for side,heel in enumerate((62,65)):
        h=gt[:,heel,1].detach().cpu().numpy();hh=np.convolve(np.pad(h,(1,1),mode='edge'),[.25,.5,.25],mode='valid')
        peaks,_=find_peaks(hh,prominence=.025,distance=8);choices=[]
        for p in peaks:
            a=max(0,p-24)+int(np.argmin(hh[max(0,p-24):p+1]));b=p+int(np.argmin(hh[p:min(len(h),p+25)]))
            if p-a>=3 and b-p>=3:choices.append((min(hh[p]-hh[a],hh[p]-hh[b]),a,int(p),b))
        if choices:
            _,a,peak,b=max(choices);u=planned['phase'][:,side]
            ix=torch.where(u<=.5,a+(peak-a)*u*2,peak+(b-peak)*(u-.5)*2)
            # During stationary/support frames use the corresponding near-ground
            # morphology, not the GT's unrelated same-frame swinging posture.
            found.append(True)
        else:
            ix=gt.new_full((len(gt),),float(np.argmin(hh)));found.append(False)
        ref=retime(gt.detach(),ix);rot=retime(rotation.detach(),ix)
        if choices:
            u=planned['phase'][:,side];mask=planned['swing_mask'][:,side]
            neutral=(1-u[:,None,None])*gt[a].detach()+u[:,None,None]*gt[b].detach()
            neutral_r=(1-u[:,None,None])*rotation[a].detach()+u[:,None,None]*rotation[b].detach()
            ref=torch.where(mask[:,None,None],ref,neutral);rot=torch.where(mask[:,None,None],rot,neutral_r)
        refs.append(ref);rots.append(rot)
    return refs,rots,found


def sequence_terms(world,gt_body,gt_rotation,pred_body,pred_rotation,planned,fps=30.,settings=None):
    s=settings or Settings()
    if s.phase_consistent_v3:
        from mix.motion.gait.root_step_phased import sequence_terms as phased_terms
        return phased_terms(world,gt_body,gt_rotation,pred_body,pred_rotation,planned,fps,s)
    target=planned['positions'];support=planned['support'];swing=1-support
    toe=torch.stack((world[:,[60,61]].mean(1),world[:,[63,64]].mean(1)),1)
    heel=world[:,[62,65]];p=torch.stack((toe,heel),2)
    # Support constrains the forefoot contact point only: heel lift is allowed.
    # v1 supervised only the forefoot while a foot was supporting.  That made
    # toe contact plus a raised heel a cheap solution.  Grounded v2 supervises
    # both toe and heel for both phases; the target already contains the
    # clearance arc for the swing foot and the floor height for support.
    if s.full_foot_support:
        weight=torch.ones_like(p[...,0])
    else:
        weight=torch.stack((torch.ones_like(support),swing),-1)
    position=(((p-target)/.05).square().mean(-1)*weight).sum()/weight.sum().clamp_min(1)
    if len(world)>1:
        vel=(torch.diff(p,dim=0)-torch.diff(target,dim=0))*fps
        pair=torch.minimum(weight[1:],weight[:-1])
        position=position+.25*((vel/.5).square().mean(-1)*pair).sum()/pair.sum().clamp_min(1)
    refs,rots,found=phase_reference(gt_body,gt_rotation,planned)
    chain=[];rotation=[];pitch=[]
    for side,ids in enumerate(((1,4,7,10),(2,5,8,11))):
        ref=refs[side];rids=(0,2,4,6) if side==0 else (1,3,5,7)
        # Shape coordination uses relative bone directions in body axes, so it
        # cannot force a particular root position or duplicate foot height targets.
        edges=list(zip(ids[:-1],ids[1:]))
        a=torch.stack([F.normalize(pred_body[:,b]-pred_body[:,a],dim=-1) for a,b in edges],1)
        b=torch.stack([F.normalize(ref[:,b]-ref[:,a],dim=-1) for a,b in edges],1)
        chain.append(((a-b)/.5).square().mean())
        rotation.append(((pred_rotation[:,rids]-rots[side][:,rids])/.25).square().mean())
        toeids=[60,61] if side==0 else [63,64];hid=62 if side==0 else 65
        allowed=F.relu(ref[:,toeids,1]-ref[:,hid:hid+1,1])+s.toe_pitch_tolerance_m
        gap=world[:,toeids,1]-world[:,hid:hid+1,1].detach()
        pitch.append((F.relu(gap-allowed)/.025).square().mean())
    ground = target[..., 0, 1].amin().detach()
    # Use the lower of the two toe markers for the safety checks.  Using their
    # mean would let one toe stay on the floor while the other was still up.
    toe_points_y=world[:,[[60,61],[63,64]],1]
    toe_y=toe_points_y.amin(-1)
    heel_y=world[:,[62,65],1]
    # During swing, the toe must leave the floor. During support, the heel is
    # explicitly kept near the floor. The lower-foot term prevents a sequence
    # from leaving both feet airborne while the planned support changes.
    if s.swing_toe_clearance_m > 0:
        toe_lift=(F.relu(s.swing_toe_clearance_m*swing-(toe_y-ground))).square().mean()
    else:
        toe_lift=world.sum()*0.
    if s.support_heel_tolerance_m > 0:
        heel_down=(F.relu(heel_y-ground-s.support_heel_tolerance_m)*support).square().sum()/support.sum().clamp_min(1.)
    else:
        heel_down=world.sum()*0.
    low_each=torch.stack((toe_y,heel_y),-1).amin(-1)
    both_air=F.relu(low_each.amin(-1)-ground-s.foot_ground_tolerance_m).square().mean()
    ground_contact=toe_lift+heel_down+both_air
    if s.foot_separation_margin_m > 0:
        # body_points coordinate 0 is the detached pelvis lateral axis.  The
        # right ankle must stay to the right of the left ankle with a margin.
        separation=pred_body[:,8,0]-pred_body[:,7,0]
        foot_separation=F.relu(s.foot_separation_margin_m-separation).square().mean()
    else:
        foot_separation=world.sum()*0.
    return dict(step_foot_trajectory=position,step_toe_pitch=torch.stack(pitch).mean(),
        step_chain_coordination=torch.stack(chain).mean(),step_chain_rotation=torch.stack(rotation).mean(),
        step_ground_contact=ground_contact,step_foot_separation=foot_separation),found


def gains(model):
    height,pitch,chain=model.toe_heel_gains
    return dict(zip(NAMES,(height,pitch,chain,model.gait_chain_gain/3,
                           model.step_ground_contact_weight,
                           model.step_foot_separation_weight)))


def losses(model,x,data,t,target_native):
    from mix.motion.gait.pelvis_relative_legs import leg_native,LEG_ROTATIONS
    from mix.motion.gait.walk_revised import body_points
    from mix.motion.gait.locomotion import world_points
    from utils.rotation_conversions import matrix_to_rotation_6d
    if getattr(model,'toe_heel_objective_version',None)in ('root_step_v4','root_step_v5'):
        from mix.motion.gait.root_step_body_frame import losses as body_losses
        return body_losses(model,x,data,t,target_native)
    native=leg_native(model,x);w=world_points(native,data);body=body_points(native,data)
    # GT body's Y is pelvis-relative for morphology; height-phase extraction
    # needs common ground height, so put world Y back only for foot landmarks.
    g=body_points(target_native.detach(),data).detach();gw=world_points(target_native.detach(),data)
    g=g.clone();g[:,:,60:66,1]=gw[:,:,60:66,1]
    r=matrix_to_rotation_6d(model.rotations(x)[:,:,LEG_ROTATIONS]);gr=matrix_to_rotation_6d(model.rotations(model._encode_motion(data).detach())[:,:,LEG_ROTATIONS]).detach()
    sums={k:x.sum()*0 for k in NAMES};count=0;tw=model.time_weight(t)
    floor=torch.as_tensor(data.get('ground_height',model.ground_height),device=x.device,dtype=x.dtype)
    floor=torch.broadcast_to(floor.reshape(-1,1) if floor.ndim==1 else floor,w.shape[:2])
    for b,a,z in old.segments(data['frame_valid']):
        pp=plan(w[b,a:z],floor[b,a],model.motion_fps,model.root_step_settings)
        values,_=sequence_terms(w[b,a:z],g[b,a:z],gr[b,a:z],body[b,a:z],r[b,a:z],pp,model.motion_fps,model.root_step_settings)
        for k,v in values.items():sums[k]+=v*(z-a)*tw[b]
        count+=z-a
    weights=gains(model)
    return {k+'_loss':v/max(count,1)*weights[k]*model.toe_heel_total_scale*model.root_step_loss_scale for k,v in sums.items()}


@torch.no_grad()
def metrics(model,native,target_native,data,prefix=''):
    if getattr(model,'toe_heel_objective_version',None)in ('root_step_v4','root_step_v5'):
        from mix.motion.gait.root_step_body_frame import metrics as body_metrics
        return body_metrics(model,native,target_native,data,prefix)
    from mix.motion.gait.locomotion import world_points
    w=world_points(native,data);rows=[]
    floor=torch.as_tensor(data.get('ground_height',model.ground_height),device=w.device)
    for b,a,z in old.segments(data['frame_valid']):
        pp=plan(w[b,a:z],floor.flatten()[min(b,floor.numel()-1)],model.motion_fps,model.root_step_settings)
        toe=torch.stack((w[b,a:z,[60,61]].mean(1),w[b,a:z,[63,64]].mean(1)),1)
        support=pp['support'];error=(toe-pp['positions'][:,:,0]).norm(dim=-1)
        rows.append(dict(step_anchor_error_cm=float((error*support).sum()/support.sum().clamp_min(1)*100),
            step_planned=len(pp['events']),step_confirmed=sum(e['confirmed'] for e in pp['events']),
            step_timeouts=sum(e['timeout'] for e in pp['events'])))
    result={prefix+k:sum(r[k] for r in rows)/max(len(rows),1) for k in rows[0]} if rows else {}
    result[prefix+'walk_coordination_score']=result.get(prefix+'step_anchor_error_cm',0.)+10*result.get(prefix+'step_timeouts',0.)
    return result
