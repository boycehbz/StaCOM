from dataclasses import dataclass

import torch

import torch.nn.functional as F

from mix.motion.gait import root_step_body_frame as body

@dataclass(frozen=True)
class Settings:
    minimum_lift_m:float=.06
    maximum_lift_m:float=.10
    gt_lift_fraction:float=.75
    overshoot_m:float=.02
    target_scale_m:float=.04
    world_lift_weight:float=3.
    body_lift_weight:float=2.
    return_weight:float=2.
    hover_weight:float=.5
    maximum_airborne_s:float=.55
    airborne_threshold_m:float=.025
    linear_hover:bool=False

    def __post_init__(self):
        import math
        from dataclasses import asdict
        if not all(math.isfinite(v) and v>=0 for v in asdict(self).values()):
            raise ValueError('Lift settings must be finite and nonnegative')
        if not 0<self.minimum_lift_m<=self.maximum_lift_m or self.target_scale_m<=0 or self.maximum_airborne_s<=0:
            raise ValueError('Invalid lift amplitude, normalization or airborne duration')

def _robust(e,scale):
    return F.smooth_l1_loss(e/scale,torch.zeros_like(e),beta=.4,reduction='none')

@torch.no_grad()
def targets(reference_local,gt_world,pp,floor,s):
    ids=((60,61,62,7),(63,64,65,8))
    ref=torch.stack([reference_local[:,list(ix)] for ix in ids],1)
    world=torch.stack([gt_world[:,list(ix)] for ix in ids],1)
    base=torch.quantile(world[...,1]-floor,.10,dim=0)
    # Foot surface markers are close to the ground; ankles have their own
    # anatomical baseline and must not be treated as sole vertices.
    base=base.clone();base[:,:3]=base[:,:3].clamp(-.015,.025)
    # The clearance target itself must agree with the strict toe<=heel rule.
    base[:,:2]=torch.minimum(base[:,:2],base[:,2:3]-.003)
    height=world[:,:,2,1]-floor
    amplitude=(torch.quantile(height,.95,dim=0)-torch.quantile(height,.10,dim=0))*s.gt_lift_fraction
    amplitude=amplitude.clamp(s.minimum_lift_m,s.maximum_lift_m)
    u=pp['phase'];sw=pp['swing_mask'].to(ref)
    arc=torch.sin(torch.pi*u).square()*sw
    increment=arc*amplitude[None]
    canonical_base=torch.quantile(ref[...,1],.10,dim=0)
    canonical_base=canonical_base.clone()
    canonical_base[:,:2]=torch.minimum(canonical_base[:,:2],canonical_base[:,2:3]-.003)
    return dict(arc=arc,amplitude=amplitude,increment=increment,
        world_baseline=base,world_height=base[None]+increment[...,None],
        body_height=canonical_base[None]+increment[...,None])

def phase_terms(local,world,reference_local,gt_world,pp,floor,fps,s):
    ids=((60,61,62,7),(63,64,65,8))
    localp=torch.stack([local[:,list(ix)] for ix in ids],1)
    worldp=torch.stack([world[:,list(ix)] for ix in ids],1)
    tt=targets(reference_local,gt_world,pp,floor,s)
    sw=pp['swing_mask'].to(local)
    world_y=worldp[...,1]-floor;local_y=localp[...,1]
    extra=s.overshoot_m*tt['arc'][...,None]
    def band(actual,target):
        # No upper penalty within a modest overshoot band. The band vanishes
        # at touchdown; a permanently airborne foot cannot keep this reward.
        low=_robust(F.relu(target-actual),s.target_scale_m)
        high=.35*_robust(F.relu(actual-target-extra),s.target_scale_m)
        return body._mean_mask(low+high,sw)
    world_lift=band(world_y,tt['world_height'])
    body_lift=band(local_y,tt['body_height'])
    # Descending targets fall continuously. Penalize excess height more during
    # the last 40% and after transfer; don't apply an upward target to support.
    descent=sw*((pp['phase']-.60)/.40).clamp(0,1)
    return_error=_robust(F.relu(world_y-tt['world_height']-extra),s.target_scale_m)
    returned=body._mean_mask(return_error,descent)
    # Soft occupancy of the preceding interval; per-foot, independent of the
    # other leg. Each point contributes, preventing an ankle/heel-only loophole.
    occupancy=torch.sigmoid(((world_y-tt['world_baseline'][None])-s.airborne_threshold_m)/.008).mean(-1)
    window=max(3,round(s.maximum_airborne_s*fps))
    hover=world.sum()*0
    if len(world)>=window:
        # A normal swing must leave a low frame within this interval. Excess
        # high occupancy on the SAME foot is costly; frames remain differentiable.
        held=occupancy.transpose(0,1).unfold(-1,window,1).mean(-1)
        if s.linear_hover:
            # Detect sustained high occupancy from the preceding window, but
            # penalize CURRENT surplus height directly. A sigmoid-only cost
            # loses its height gradient for high hovering feet. Do not pull
            # earlier, legitimately rising frames down retroactively.
            late=((held.transpose(0,1)-.85)/.15).clamp(0,1).detach()
            surplus=F.relu(world_y[window-1:]-tt['world_baseline'][None]-s.airborne_threshold_m)
            hover=(_robust(surplus,s.target_scale_m).mean(-1)*late).mean()
        else:
            hover=F.relu(held-.85).square().mean()
    # Explicit expected rise/fall velocity, not a demand for motionless swing.
    speed=world.sum()*0;accel=world.sum()*0
    if len(world)>1:
        pair=sw[1:]*sw[:-1]
        dy=torch.diff(tt['world_height'],dim=0)*fps
        speed=body._mean_mask(_robust(torch.diff(world_y,dim=0)*fps-dy,.5),pair)
    if len(world)>2:
        trip=sw[2:]*sw[1:-1]*sw[:-2]
        da=torch.diff(tt['world_height'],n=2,dim=0)*fps**2
        accel=body._mean_mask(_robust(torch.diff(world_y,n=2,dim=0)*fps**2-da,8.),trip)
    # Both toes must be <= the SAME foot's heel in world Y. Heel detached to
    # prevent raising it merely to avoid toe-up cost. Shape/root are scoped
    # out upstream through leg_native.
    toe_gap=worldp[:,:,:2,1]-worldp[:,:,2:3,1].detach()
    pitch=(F.relu(toe_gap)/.02).square().mean()
    diff_actual=localp[:,0,2,1]-localp[:,1,2,1]
    diff_target=tt['body_height'][:,0,2]-tt['body_height'][:,1,2]
    difference=_robust(diff_actual-diff_target,.05).mean()
    return dict(world_lift=world_lift,body_lift=body_lift,descent_return=returned,
        hover=hover,rise_fall_velocity=speed,rise_fall_acceleration=accel,
        strict_toe_pitch=pitch,heel_difference=difference,
        targets=tt,world_points=worldp,body_points=localp)

def articulation_terms(local,reference_local,world,gt_world,rot,gt_rot,pp,floor,fps,s,stance_settings=None):
    base,d=body.articulation_terms(local,reference_local,world,gt_world,rot,gt_rot,pp,floor,fps)
    p=phase_terms(local,world,reference_local,gt_world,pp,floor,fps,s)
    # Replace conflicting weak swing-height/velocity references. Keep chain,
    # forward, penetration, and support-only speed/anchor constraints.
    base['step_foot_trajectory']=(.75*d['forward']+1.5*p['heel_difference']+
        s.world_lift_weight*p['world_lift']+s.body_lift_weight*p['body_lift']+
        s.return_weight*p['descent_return']+s.hover_weight*p['hover']+
        .10*p['rise_fall_velocity']+.05*p['rise_fall_acceleration'])
    base['step_toe_pitch']=p['strict_toe_pitch']
    d.update(p)
    if stance_settings is not None and stance_settings.enabled:
        from mix.motion.gait.root_step_stance import apply
        base,d=apply(base,d,local,world,gt_world,rot,pp,floor,fps,stance_settings)
    return base,d

@torch.no_grad()
def support_mask(model,data):
    """GT root travel supplies expected phase, never a support-label list."""
    from mix.motion.gait.locomotion import world_points
    from utils.body import native_from_motion
    from mix.motion.gait.root_step_gait import old
    native=data.get('native_joints')
    if native is None:
        _,native=native_from_motion(model,model._encode_motion(data),vertices=False)
    gt=world_points(native.detach(),data)
    result=gt.new_zeros(*gt.shape[:2],2)
    for b,a,z in old.segments(data['frame_valid']):
        result[b,a:z]=body.schedule(gt[b,a:z],model.motion_fps,model.root_step_settings)['support']
    return result
