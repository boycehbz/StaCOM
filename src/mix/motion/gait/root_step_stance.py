from dataclasses import dataclass,asdict

import math

import torch

import torch.nn.functional as F

from mix.motion.gait.root_step_body_frame import _mean_mask

IDS=((60,61,62,7),(63,64,65,8))

@dataclass(frozen=True)
class Settings:
    enabled:bool=False
    anchor_scale_m:float=.01
    speed_scale_mps:float=.08
    support_acceleration_scale_mps2:float=2.
    jitter_scale_m:float=.005
    anchor_weight:float=2.
    speed_weight:float=1.
    support_acceleration_weight:float=.2
    swing_jitter_weight:float=.25
    solver_anchor_weight:float=4000.
    solver_speed_weight:float=20.
    solver_jitter_weight:float=4000.

    def __post_init__(self):
        for k,v in asdict(self).items():
            if not math.isfinite(v) or v<0 or ('scale' in k and v==0):raise ValueError(k)

def points(world):return torch.stack([world[:,list(ix)] for ix in IDS],1)

def _robust(x,scale):return F.smooth_l1_loss(x/scale,torch.zeros_like(x),beta=1.,reduction='none')

def intervals(mask):
    mask=mask.bool()
    a=torch.where(mask & ~F.pad(mask[:-1],(1,0),value=False))[0].tolist()
    z=torch.where(mask & ~F.pad(mask[1:],(0,1),value=False))[0].tolist()
    return list(zip(a,z))

@torch.no_grad()
def anchors(world,pp,ground_y=None):
    """Save one detached XYZ anchor per marker per support interval."""
    p=points(world);out=p.detach().clone()
    for side in range(2):
        for a,z in intervals(pp['support'][:,side]):
            out[a:z+1,side]=p[a,side].detach()
            if ground_y is not None:out[a:z+1,side,:,1]=ground_y[side]
    return out

def high_frequency(p):
    # Residual to a five-frame binomial curve. Constant position/velocity have
    # zero residual; smooth swing arcs cost far less than framewise shaking.
    if len(p)<5:return p[:0]
    low=(p[:-4]+4*p[1:-3]+6*p[2:-2]+4*p[3:-1]+p[4:])/16
    return p[2:-2]-low

def terms(world,gt_world,pp,floor,fps,s):
    p=points(world);sw=pp['swing_mask'].to(p);su=pp['support'].to(p);zero=p.sum()*0
    # Calibrated marker offsets, including a separate anatomical ankle offset.
    ground=torch.quantile(points(gt_world.detach())[...,1]-floor,.1,dim=0)
    ground[:,:3]=ground[:,:3].clamp(0,.025)
    target=anchors(world,pp,ground+floor)
    delta=p-target
    anchor=_mean_mask(_robust(delta,s.anchor_scale_m)+.25*(F.relu(delta.abs()-.01)/.05).square(),su)
    speed=zero;acc=zero
    if len(p)>1:
        pair=su[1:]*su[:-1]
        speed=_mean_mask(_robust(torch.diff(p,dim=0)*fps,s.speed_scale_mps),pair)
    if len(p)>2:
        trip=su[2:]*su[1:-1]*su[:-2]
        acc=_mean_mask(_robust(torch.diff(p,n=2,dim=0)*fps**2,s.support_acceleration_scale_mps2),trip)
    jitter=zero
    if len(p)>=5:
        # Never smooth across support transfer or invalid segment boundaries.
        swing5=sw[:-4]*sw[1:-3]*sw[2:-2]*sw[3:-1]*sw[4:]
        jitter=_mean_mask(_robust(high_frequency(p),s.jitter_scale_m),swing5)
    return dict(anchor=anchor,speed=speed,support_acceleration=acc,swing_jitter=jitter,target=target)

def apply(base,d,local,world,gt_world,rot,pp,floor,fps,s):
    """Replace weak stance penalties and release body-local GT references."""
    new=terms(world,gt_world,pp,floor,fps,s)
    base['step_ground_contact']=(base['step_ground_contact']-.5*d['world_support_velocity']-.25*d['world_support_anchor']+
        s.anchor_weight*new['anchor']+s.speed_weight*new['speed']+
        s.support_acceleration_weight*new['support_acceleration'])
    feet=torch.stack((local[:,[60,61,62]],local[:,[63,64,65]]),1)
    forward=_mean_mask(_robust(feet[...,2]-d['desired'][...,2],.08),pp['swing_mask'])
    base['step_foot_trajectory']=base['step_foot_trajectory']-.75*d['forward']+.75*forward+s.swing_jitter_weight*new['swing_jitter']
    # A planted foot moves BACK relative to an advancing pelvis. Do not demand
    # that its chain keep following a fixed body-local swing reference as well.
    chain=[];rotation=[]
    for side,ids in enumerate(((1,4,7,10),(2,5,8,11))):
        ref=d['phase_reference'][side];edges=list(zip(ids[:-1],ids[1:]))
        a=torch.stack([F.normalize(local[:,v]-local[:,u],dim=-1) for u,v in edges],1)
        b=torch.stack([F.normalize(ref[:,v]-ref[:,u],dim=-1) for u,v in edges],1)
        chain.append(_mean_mask(((a-b)/.5).square(),pp['swing_mask'][:,side]))
        ix=(0,2,4,6) if side==0 else (1,3,5,7)
        rotation.append(_mean_mask(_robust(rot[:,ix]-d['phase_rotation'][side][:,ix],.25),pp['swing_mask'][:,side]))
    base['step_chain_coordination']=torch.stack(chain).mean()
    base['step_chain_rotation']=torch.stack(rotation).mean()
    d.update(stance=new,swing_only_forward=forward)
    return base,d

@torch.no_grad()
def solver_reference(model,native,data,vertices):
    from mix.motion.gait.locomotion import world_points
    from mix.motion.gait.root_step_body_frame import schedule
    from mix.motion.gait.root_step_gait import old
    from mix.motion.objectives.grounding import vertex_heights,ground_plane,foot_heights
    heights=vertex_heights(vertices,ground_plane(data,model.ground_height))
    sole=foot_heights(heights,model.left_foot_vertices,model.right_foot_vertices)
    w=world_points(native,data);result=[]
    for b,a,z in old.segments(data['frame_valid']):
        if getattr(model,'learned_gait_enabled',False):
            from mix.motion.gait.learned_gait import inference_phase
            pp=inference_phase(model,w[b,a:z],b,a,z)
            # A predicted 'planted' state cannot freeze a foot already airborne.
            # Native geometry has already been transformed to world coordinates.
            floor=torch.as_tensor(data.get('ground_height',model.ground_height),device=w.device,dtype=w.dtype)
            floor=torch.broadcast_to(floor.reshape(-1,1) if floor.ndim==1 else floor,w.shape[:2])
            near=(points(w[b,a:z])[:,:,:3,1]-floor[b,a:z,None,None]).amin(-1)<=.025
            if getattr(model,'foot_landing_repair_enabled',False):
                # Penetrating feet are not valid planted anchors. Wait for
                # actual sole contact; landing remains a separate live cost.
                near=(sole[b,a:z].abs()<=.01)
            pp['support']=pp['support']*near
        else:
            pp=schedule(w[b,a:z],model.motion_fps,model.root_step_settings)
        target=anchors(w[b,a:z],pp)
        for side in range(2):
            for lo,hi in intervals(pp['support'][:,side]):
                target[lo:hi+1,side,:,1]-=sole[b,a+lo,side]
        result.append((b,a,z,pp,target))
    return result

def solver_cost(model,candidate,data,reference):
    from mix.motion.gait.pelvis_relative_legs import leg_native
    from mix.motion.gait.locomotion import world_points
    decode=leg_native
    if getattr(model,'learned_gait_forward_enabled',False):
        from mix.motion.gait.learned_gait_forward import gait_native
        decode=gait_native
    w=world_points(decode(model,candidate),data);s=model.root_stance_settings
    result=w.new_zeros(w.shape[:2]);support_speed=[];drift=[]
    for b,a,z,pp,target in reference:
        p=points(w[b,a:z]);su=pp['support'].to(p)
        if getattr(model,'learned_gait_enabled',False):
            from mix.motion.gait.learned_gait import physical_diagnostics
            if getattr(model,'learned_gait_forward_enabled',False):
                from mix.motion.gait.learned_gait_forward import physical_diagnostics
            floor=torch.as_tensor(data.get('ground_height',model.ground_height),device=w.device,dtype=w.dtype)
            floor=torch.broadcast_to(floor.reshape(-1,1) if floor.ndim==1 else floor,w.shape[:2])
            extra={}
            if getattr(model,'learned_gait_forward_enabled',False) and (model.learned_gait_settings.takeoff_release or model.learned_gait_settings.full_swing_support_release):
                from mix.motion.gait.root_step_body_frame import canonical
                frame=data.get('motion_frame',data['obj_pose'])[...,:3,:3]
                root=(frame@model.rotations(candidate)[:,:,0])[b,a:z].detach()
                phase=model.last_gait_plan['state'][b,a:z].argmax(-1).detach()
                extra=dict(phase=phase,local=canonical(w[b,a:z],root),takeoff_release=model.learned_gait_settings.takeoff_release,full_swing_support_release=model.learned_gait_settings.full_swing_support_release)
            d=physical_diagnostics(w[b,a:z],floor[b,a],model.motion_fps,**extra)
            # XZ anchors only for predicted support that was actually grounded.
            # Upward takeoff is never pulled down by the old XYZ anchor.
            error=(p-target)[...,[0,2]].square().sum(-1).mean(-1)
            cost=s.solver_anchor_weight*(error*su).sum(-1)/su.sum(-1).clamp_min(1)
            jitter=d.get('continuous_jitter',d['air_jitter'])
            jitter_weight=1. if getattr(model,'learned_gait_forward_enabled',False) else .2
            cost=cost+2*(d['slip']+d['floor']+d['floating']+.25*d['pitch'])+jitter_weight*jitter
            if getattr(model,'foot_landing_repair_enabled',False):
                from mix.motion.refinement.foot_landing_repair import per_foot_terms,settings
                repair=settings(model)
                phases=model.last_gait_plan['state'][b,a:z].argmax(-1).detach()
                per=per_foot_terms(p[:,:,:3,1]-floor[b,a:z,None,None],phases,
                    tolerance=repair.landing_tolerance_m,toe_tolerance=repair.toe_tolerance_m)
                # Per-frame vector, not a clip scalar broadcast over every frame.
                cost=cost+repair.landing_weight*per['landing'].mean(-1)
                cost=cost+repair.pitch_weight*per['pitch'].mean(-1)+repair.lowering_weight*per['lowering'].mean(-1)
            if getattr(model,'learned_gait_forward_enabled',False) and (model.learned_gait_settings.root_foot_pacing or model.learned_gait_settings.cycle_stability):
                from mix.motion.gait import root_foot_pacing as pacing
                rotations=model.rotations(candidate)[b,a:z,list(pacing.ROTATION_IDS)]
                cost=cost+model.learned_gait_settings.physical_rotation_weight*pacing.rotation_jitter(rotations)
            if getattr(getattr(model,'learned_gait_settings',None),'cycle_stability',False):
                from mix.motion.gait import gait_cycle_stability as cycle
                settings=model.learned_gait_settings
                heights=p[...,1]-floor[b,a]
                hover,_=cycle.prolonged_hover(heights,cycle.baseline(like=heights),model.motion_fps,settings.max_swing_seconds)
                cost=cost+settings.cycle_hover_weight*hover+settings.cycle_jerk_weight*cycle.joint_jerk(w[b,a:z])
            drift.append(((p-target)[...,[0,2]].norm(dim=-1)*su[...,None]).amax())
            if len(p)>1:
                pair=d['grounded'][1:]&d['grounded'][:-1]
                v=torch.diff(p,dim=0)[...,[0,2]]*model.motion_fps
                support_speed.append((v.norm(dim=-1).mean(-1)*pair).sum()/pair.sum().clamp_min(1))
            result[b,a:z]=cost
            continue
        error=(p-target).square().sum(-1).mean(-1)
        cost=s.solver_anchor_weight*(error*su).sum(-1)/su.sum(-1).clamp_min(1)
        drift.append(((p-target)[...,[0,2]].norm(dim=-1)*su[...,None]).amax())
        if len(p)>1:
            pair=su[1:]*su[:-1];v=torch.diff(p,dim=0)*model.motion_fps
            cost[1:]+=s.solver_speed_weight*(v.square().sum(-1).mean(-1)*pair).sum(-1)/pair.sum(-1).clamp_min(1)
            support_speed.append((v.norm(dim=-1).mean(-1)*pair).sum()/pair.sum().clamp_min(1))
        if len(p)>=5:
            # High-frequency penalty only within an unchanged phase.
            stable=(pp['swing_mask'][:-4]==pp['swing_mask'][1:-3])&(pp['swing_mask'][1:-3]==pp['swing_mask'][2:-2])&(pp['swing_mask'][2:-2]==pp['swing_mask'][3:-1])&(pp['swing_mask'][3:-1]==pp['swing_mask'][4:])
            h=high_frequency(p).square().sum(-1).mean(-1)
            cost[2:-2]+=s.solver_jitter_weight*(h*stable).mean(-1)
        result[b,a:z]=cost
    zero=w.sum()*0
    return result,dict(stance_anchor_max_m=torch.stack(drift).amax() if drift else zero,
        stance_mean_speed_mps=torch.stack(support_speed).mean() if support_speed else zero)

@torch.no_grad()
def audit(model,native,data,reference):
    from mix.motion.gait.locomotion import world_points
    w=world_points(native,data);speeds=[];drifts=[];jitter=[]
    for b,a,z,pp,target in reference:
        p=points(w[b,a:z]);su=pp['support'].bool()
        drifts.append((p-target)[...,[0,2]].norm(dim=-1)[su].flatten())
        if len(p)>1:
            pair=su[1:]&su[:-1]
            speeds.append((torch.diff(p,dim=0)*model.motion_fps).norm(dim=-1)[pair].flatten())
        if len(p)>=5:
            stable=(su[:-4]==su[1:-3])&(su[1:-3]==su[2:-2])&(su[2:-2]==su[3:-1])&(su[3:-1]==su[4:])
            jitter.append(high_frequency(p).norm(dim=-1)[stable].flatten())
    def stat(rows,kind):
        rows=[r for r in rows if r.numel()]
        if not rows:return 0.
        v=torch.cat(rows)
        return float(v.mean() if kind=='mean' else v.amax() if kind=='max' else torch.quantile(v,.95))
    return dict(support_speed_mean_mps=stat(speeds,'mean'),support_speed_p95_mps=stat(speeds,'p95'),
        support_anchor_max_xz_m=stat(drifts,'max'),foot_high_frequency_p95_m=stat(jitter,'p95'))
