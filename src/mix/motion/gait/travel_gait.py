"""GT-count-free walking: detached travel bounds and completed lift/land cycles.

No GT motion, phase labels, stance lists or foot-position anchors enter this
module. A differentiable event observer counts completed ground->air->ground
cycles. Its state observes motion; it never constrains a foot to stay in place.
"""
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F

LOSS_NAMES=('gait_travel_step_count','gait_step_cycle_quality','gait_step_launch')

@dataclass(frozen=True)
class Settings:
    min_step_leg_ratio: float=.25
    max_step_leg_ratio: float=.80
    max_steps_per_second: float=3.
    landing_m: float=.035
    landing_band_m: float=.010
    clearance_leg_ratio: float=.09
    clearance_min_m: float=.06
    clearance_max_m: float=.09
    lift_band_m: float=.015
    swing_leg_ratio: float=.05
    persistence_frames: int=3
    window_frames: int=60
    boundary_steps: float=.5
    stationary_allowance_steps: float=2.

def init(model,config):
    model.travel_gait_enabled=bool(getattr(config,'travel_gait_enabled',False))
    model.travel_gait_settings=Settings(**getattr(config,'travel_gait_settings',{}))
    s=model.travel_gait_settings
    if not (0<s.min_step_leg_ratio<s.max_step_leg_ratio and s.persistence_frames>=2
            and s.window_frames>=2*s.persistence_frames and s.max_steps_per_second>0
            and s.landing_m+s.landing_band_m<=s.clearance_min_m):
        raise ValueError('Invalid travel gait settings')
    model.travel_gait_gains=tuple(float(getattr(config,k+'_gain',default))
                                 for k,default in zip(LOSS_NAMES,(2.,1.,1.)))
    if not all(math.isfinite(x) and x>=0 for x in model.travel_gait_gains):
        raise ValueError('Invalid travel gait gains')
    if model.travel_gait_enabled:model.locomotion_loss_names+=LOSS_NAMES

def smoothstep(x):
    """Disjoint high/low bands prevent a hovering plateau counting cycles."""
    z=x.clamp(0,1)
    return z.square()*(3-2*z)

def observed_geometry(world,floor,settings):
    floor=torch.as_tensor(floor,device=world.device,dtype=world.dtype).detach()
    h=world[:,[62,65],1]-floor[...,None]
    # Both thigh and shank lengths, detached from pose/shape/scale gradients.
    lengths=(world[:,[1,2]]-world[:,[4,5]]).norm(dim=-1)+(world[:,[4,5]]-world[:,[7,8]]).norm(dim=-1)
    leg=lengths.detach().mean().clamp(.3,1.5)
    root=world[:,0,[0,2]].detach()
    if len(root)>=5:
        root=F.avg_pool1d(F.pad(root.T[None],(2,2),mode='replicate'),5,stride=1)[0].T
    lift=(leg*settings.clearance_leg_ratio).clamp(settings.clearance_min_m,settings.clearance_max_m)
    return h,root,leg,lift

def ankle_coordinates(world):
    """Pelvis-relative ankle swing in detached horizontal body axes."""
    lateral=(world[:,2]-world[:,1]).detach().clone();lateral[:,1]=0
    lateral=F.normalize(lateral,dim=-1,eps=1e-6)
    up=torch.zeros_like(lateral);up[:,1]=1
    forward=torch.cross(lateral,up,dim=-1)
    basis=torch.stack((lateral,forward),-1)
    return torch.einsum('tji,tnj->tni',basis,world[:,[7,8]]-world[:,:1])

def affine_scan(a,b):
    """Parallel prefix for state[t]=a[t]*state[t-1]+b[t], state[-1]=0.

    Logarithmic kernel launches instead of a Python/autograd loop per frame;
    supports exactly-zero coefficients without dividing by prefix products.
    """
    offset=1
    while offset<len(b):
        next_b=torch.cat((b[:offset],b[offset:]+a[offset:]*b[:-offset]),0)
        a=torch.cat((a[:offset],a[offset:]*a[:-offset]),0)
        b=next_b;offset*=2
    return b

def exclusive_product(x):
    return torch.cat((torch.ones_like(x[:1]),x[:-1].cumprod(0)),0)

def previous(x):
    return torch.cat((torch.zeros_like(x[:1]),x[:-1]),0)

def cycle_events(height,ankle,lift,leg,settings):
    """Soft finite-state event observer, with no detached generated-foot masks.

    Unobserved->grounded->airborne->grounded. Each completed cycle is counted
    once. Stable low/high probabilities have disjoint support, hence stationary
    feet and fixed hovering feet cannot manufacture cycles by waiting.
    """
    n=len(height);k=min(settings.persistence_frames,n)
    padded=F.pad(height.T[None],(k-1,0),mode='replicate')[0].T
    windows=padded.unfold(0,k,1)
    high_start=torch.maximum(lift-settings.lift_band_m,lift.new_tensor(settings.landing_m+settings.landing_band_m))
    high=smoothstep((windows.amin(-1)-high_start)/(lift-high_start).clamp_min(.001))
    low=smoothstep((settings.landing_m+settings.landing_band_m-windows.amax(-1))/settings.landing_band_m)
    # Incomplete initial persistence window cannot invent a grounded prefix.
    prefix=(torch.arange(n,device=height.device)>=k-1).to(height)[:,None]
    high=high*prefix;low=low*prefix
    # Opposite foot must be near the floor at takeoff. This observes both
    # feet continuously and never masks a loss when both feet float.
    takeoff=high*low.flip(-1)
    unseen_previous=exclusive_product(1-low)
    air=affine_scan(1-low-takeoff,takeoff*(1-unseen_previous))
    air_previous=previous(air)
    starts=(1-unseen_previous-air_previous)*takeoff
    moment=affine_scan((1-low)[...,None],starts[...,None]*ankle)
    progress=(ankle-previous(moment)/air_previous[...,None].clamp_min(1e-6)).norm(dim=-1)
    lands=air_previous*low*smoothstep(progress/(settings.swing_leg_ratio*leg))
    event=lands*(1-lands.flip(-1))
    idle=1-event.sum(-1)
    last_previous=previous(affine_scan(idle[:,None],event))
    none_previous=exclusive_product(idle)
    effective=(event*(last_previous.flip(-1)+none_previous[:,None])).sum(-1)
    repeat=(event*last_previous).sum(-1)
    return dict(effective=effective,repeat=repeat,completed=lands,air=air,
                overlap=high.prod(-1),high=high,low=low)

def bounds(root,leg,fps,settings):
    # A 1mm/frame dead zone removes tiny root noise, not actual travel. No
    # gradient can reduce travel/leg length to make the demand easier.
    distance=(torch.diff(root,dim=0).norm(dim=-1)-.001).clamp_min(0).sum().detach()
    duration=max((len(root)-1)/fps,1/fps)
    lower=(distance/(settings.max_step_leg_ratio*leg)-settings.boundary_steps).clamp_min(0)
    upper=torch.minimum(distance/(settings.min_step_leg_ratio*leg)+settings.stationary_allowance_steps,
                        distance.new_tensor(duration*settings.max_steps_per_second+settings.boundary_steps))
    lower=torch.minimum(lower,upper)
    return lower.detach(),upper.detach(),distance

def sequence_terms(world,floor=0.,fps=30.,settings=None, *, include_ground_penalties=True,
                   include_launch_bootstrap=True):
    """Generated world joints only: returns losses and auditable diagnostics."""
    s=settings or Settings();n=len(world);zero=world.sum()*0
    if n<2*s.persistence_frames:
        return {k:zero for k in LOSS_NAMES},dict(effective_steps=zero.detach(),distance_m=zero.detach())
    h,root,leg,lift=observed_geometry(world,floor,s)
    ankle=ankle_coordinates(world)
    ev=cycle_events(h,ankle,lift,leg,s)
    length=min(s.window_frames,n);stride=max(1,length//2)
    spans=[(0,n)]
    if n>length:
        starts=list(range(0,n-length+1,stride))
        if starts[-1]!=n-length:starts.append(n-length)
        spans += [(i,i+length) for i in starts]
    counts=[];launch=[]
    for a,b in spans:
        lo,hi,distance=bounds(root[a:b],leg,fps,s)
        count=ev['effective'][a:b].sum()
        counts.append(F.relu(lo-count).square()+F.relu(count-hi).square())
        if not include_launch_bootstrap:
            # Per-frame toe/heel targets remain active. Do not resurrect the
            # achieved-once window extrema that can exempt later missed lifts.
            launch.append(zero)
            continue
        # Explicit bootstrap: at an exactly flat trajectory the event count
        # is correctly zero but has zero derivative. A missing-step signal
        # must still reach feet, encouraging BOTH clearance and return to floor.
        # This does not choose GT frames, a footfall phase, or a stance list.
        missing=(lo-count).clamp(0,1).detach()
        trace=h[a:b]
        durable=trace.unfold(0,min(s.persistence_frames,len(trace)),1)
        swing_extent=(ankle[a:b].max(0).values-ankle[a:b].min(0).values).norm(dim=-1)
        launch.append(missing*(F.relu(lift-durable.amin(-1).max(0).values).square().mean()
                              +F.relu(durable.amax(-1).min(0).values-s.landing_m).square().mean()
                              +F.relu(s.swing_leg_ratio*leg-swing_extent).square().mean())/.03**2)
    # Count meaningful complete cycles, discourage repeating one side and
    # walking with both feet high. Neither term anchors a grounded foot.
    quality=ev['repeat'].sum()/ev['completed'].sum().clamp_min(1)+ev['overlap'].mean()
    if include_ground_penalties:
        # integrated_v2 has the existing dense-mesh physical floor objectives;
        # do not add another landmark-minimum floor penalty inside cycle quality.
        foot_low=world[:,60:66,1].reshape(n,2,3).amin(-1)-torch.as_tensor(floor,device=world.device,dtype=world.dtype).detach()[...,None]
        quality=quality+(F.relu(-foot_low)/.02).square().mean()
        quality=quality+(F.relu(foot_low.amin(-1)-s.landing_m)/.03).square().mean()
    # Holding a raised foot for >1.2s cannot replace lift/land cycles. Only
    # complete interior windows contribute, so clip boundaries remain free.
    dwell=max(2,round(1.2*fps))
    if n>=dwell:
        held=ev['air'].unfold(0,dwell,1).mean(-1)
        overdue=F.relu(held-.85)
        quality=quality+overdue.square().mean()
        quality=quality+(overdue.detach()*(F.relu(h[dwell-1:]-s.landing_m)/.03).square()).mean()
    values=dict(zip(LOSS_NAMES,(torch.stack(counts).mean(),quality,torch.stack(launch).mean())))
    lo,hi,distance=bounds(root,leg,fps,s)
    details=dict(effective_steps=ev['effective'].sum(),completed_cycles=ev['completed'].sum(),
                 repeated_side=ev['repeat'].sum(),minimum_steps=lo,maximum_steps=hi,distance_m=distance,
                 leg_length_m=leg,required_clearance_m=lift,both_feet_high=ev['overlap'].mean())
    return values,details

def strict_events(world,floor=0.,fps=30.,settings=None):
    """Non-differentiable reporting only; never used as training selectors."""
    s=settings or Settings()
    with torch.no_grad():
        h,root,leg,lift=observed_geometry(world,floor,s)
        ankle=ankle_coordinates(world).cpu().numpy();anchor=[None,None]
        low=(h<=s.landing_m).cpu().numpy();high=(h>=lift).cpu().numpy()
        state=[0,0];low_run=[0,0];high_run=[0,0];invalid=[False,False]
        events=[];last=None;effective=[];repeat=0;k=s.persistence_frames
        for t in range(len(h)):
            completed=[]
            for side in (0,1):
                low_run[side]=low_run[side]+1 if low[t,side] else 0
                high_run[side]=high_run[side]+1 if high[t,side] else 0
                if state[side]==0 and low_run[side]>=k:state[side]=1
                if state[side]==1 and high_run[side]>=k and low[t,1-side]:
                    state[side]=2;invalid[side]=False;anchor[side]=ankle[t,side].copy()
                elif state[side]==2:
                    if high[t,1-side]:invalid[side]=True
                    if low_run[side]>=k:
                        swing=float(((ankle[t,side]-anchor[side])**2).sum()**.5)
                        if not invalid[side] and swing>=s.swing_leg_ratio*float(leg):completed.append(side)
                        state[side]=1
            for side in completed:
                events.append((t,side))
                if len(completed)==1 and side!=last:effective.append((t,side))
                else:repeat+=1
                last=side
        lo,hi,distance=bounds(root,leg,fps,s)
    return dict(completed_cycles=len(events),effective_steps=len(effective),repeated_side=repeat,
                events=events,effective_events=effective,minimum_steps=float(lo),maximum_steps=float(hi),
                distance_m=float(distance),required_clearance_m=float(lift),leg_length_m=float(leg))
