from dataclasses import dataclass

import math

import torch

import torch.nn.functional as F

from mix.motion.gait.root_step_stance import points

from mix.motion.gait import learned_gait as g

@dataclass(frozen=True)
class Settings:
    landing_weight: float = 8.
    pitch_weight: float = 3.
    lowering_weight: float = 1.
    swing_clearance_weight: float = 0.
    swing_clearance_m: float = .03
    sole_gt_tracking_weight: float = 0.
    continuous_clearance: bool = False
    continuous_lowering: bool = False
    true_stance_weight: float = 0.
    true_stance_flat_weight: float = 0.
    true_stance_speed_weight: float = 0.
    training_true_stance_weight: float = 0.
    landing_tolerance_m: float = .01
    toe_tolerance_m: float = .005
    training_landing_weight: float = 1.
    chain_mix: float = .25
    fourth_difference_scale: float = 1.
    collision_linear_weight: float = 40.
    extra_body_iterations: int = 8
    foot_iterations: int = 16
    ankle_trust_deg: float = 45.
    leg_trust_deg: float = 25.
    toe_trust_deg: float = 45.
    ankle_correction_pose_weight: float = 0.
    ankle_correction_acceleration_weight: float = 0.

    def __post_init__(self):
        for k,v in vars(self).items():
            if not math.isfinite(v) or v < 0: raise ValueError(k)
        if self.chain_mix > 1 or self.extra_body_iterations > 64 or self.foot_iterations>64 or self.ankle_trust_deg>60 or self.toe_trust_deg>60 or self.leg_trust_deg>45: raise ValueError('Invalid repair settings')

def settings(model):
    return Settings(**getattr(model,'foot_landing_repair_settings',{}))

def per_foot_terms(heights, phase, reference=None, tolerance=.01, toe_tolerance=.005):
    """T,2,3 toe/small-toe/heel world heights above the floor.

    Planted = all three material markers approach their anatomical floor
    offsets. Lowering = discourage increasing height, without inventing a
    duration or step target. Rising has exactly zero landing/descent force.
    Pitch acts per foot and never asks the heel to rise to evade the error.
    """
    baseline=heights.new_tensor([.005,.005,.015])
    support=(phase.detach()==0).to(heights)
    h=heights-baseline
    excess=F.relu(h-tolerance)
    # Per-foot normalization is fixed: another grounded foot cannot hide it.
    landing=(g.robust(excess,.03)+.25*(excess/.06).square()).mean(-1)*support
    pitch_excess=F.relu(heights[:,:,:2]-heights[:,:,2:3].detach()-toe_tolerance)
    pitch=(g.robust(pitch_excess,.025)+.25*(pitch_excess/.05).square()).mean(-1)
    lowering=torch.zeros_like(support)
    if len(heights)>1:
        down=(phase[1:]==2)&(phase[:-1]==2)
        # A descending foot is permitted to move quickly; penalize upward
        # reversal only. Landing completion is enforced by its planted state.
        reverse=F.relu(h[1:]-h[:-1]-.002)
        lowering[1:]=g.robust(reverse,.015).mean(-1)*down
    return dict(landing=landing,pitch=pitch,lowering=lowering,
                planted_gap_m=excess.amax(-1)*support,
                toe_excess_m=pitch_excess.amax(-1))

def swing_clearance(sole_heights, phase, valid=None, minimum=.03, continuous=False, decay_lowering=False):
    """Soft three-centimetre clearance for the *whole* sole of each foot.

    ``sole_heights`` is ``(..., 2)`` and is computed from the minimum of the
    actual SMPL-X foot vertices.  State 1 is the learned rising/swing state;
    planted and lowering frames are deliberately free to approach the floor.
    This is a per-foot term, so one foot reaching the target cannot hide the
    other foot's drag.  It is a soft training signal, not a claim that every
    generated frame is guaranteed to clear the floor.
    """
    if sole_heights.shape[-1] != 2 or phase.shape != sole_heights.shape:
        raise ValueError('swing_clearance expects left/right sole heights')
    if continuous:
        from mix.motion.gait.gait_continuity import envelope
        ramp=envelope(phase,valid,decay_lowering=decay_lowering).to(sole_heights)
        swing=(phase.detach()!=0).to(sole_heights)
        target=ramp*minimum
    else:
        swing = (phase.detach() == 1).to(sole_heights)
        target=sole_heights.new_tensor(float(minimum))
    deficit = F.relu(target - sole_heights)
    value = g.robust(deficit, .01) + .25 * (deficit / .03).square()
    mask=torch.ones_like(value)
    if valid is not None:
        mask = valid.to(value)
        while mask.ndim < value.ndim:
            mask = mask.unsqueeze(-1)
    return value * swing * mask, deficit * swing * mask

def leg_surface(model, x, data):
    """Decode once with direct gradients restricted to eight leg rotations."""
    from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS
    from utils.body import native_from_motion
    from mix.motion.objectives.grounding import ground_plane, vertex_heights, foot_heights
    mask=x.new_zeros(x.shape[-1])
    for joint in LEG_ROTATIONS:
        mask[6*joint:6*(joint+1)]=1
    scoped=x.detach()+(x-x.detach())*mask
    vertices,native=native_from_motion(model,scoped,vertices=True)
    # Vertices are already in the motion frame; the plane is expressed there.
    sole=foot_heights(vertex_heights(vertices,ground_plane(data,model.ground_height)),
                      model.left_foot_vertices,model.right_foot_vertices)
    return native,sole

def sole_gt_tracking(sole, teacher_sole, phase, valid, minimum, continuous=False, decay_lowering=False):
    """Continue following GT beyond the floor; lowering follows GT back down.

    The six-centimetre floor applies only to rising. GT higher than this
    remains the target. Support and descent retain their recorded heights.
    Cached GT uses the same real mesh vertex sets and world ground plane.
    """
    target = teacher_sole.detach()
    if continuous:
        from mix.motion.gait.gait_continuity import envelope
        ramp=envelope(phase,valid,decay_lowering=decay_lowering).to(sole)
        # Preserve the GT shape/time trajectory and raise its central swing
        # only where needed; no full-height step at the category boundary.
        target=torch.where(phase.detach()!=0,torch.maximum(target,minimum*ramp),target)
    else:
        target = torch.where(phase.detach()==1, target.clamp_min(minimum), target)
    error = sole-target
    cost = g.robust(error, .03)+.25*(error/.06).square()
    mask = valid.to(cost)
    while mask.ndim < cost.ndim: mask=mask.unsqueeze(-1)
    return cost*mask, target

def training_landing(world,teacher,valid):
    """Continuous GT landing proximity, all frames; no support membership list.

    Geometry is supplied by leg_native so root/shape cannot fake compliance.
    GT offsets are fixed, and stance strength does not depend on prediction.
    """
    h=points(world)[:,:,:3,1];q=points(teacher.detach())[:,:,:3,1]
    base=q.quantile(.1,dim=0)
    proximity=torch.exp(-((q-base)/.03).square()).detach()
    error=h-q
    value=(g.robust(error,.03)+.1*(error/.06).square())*proximity
    return (value.mean((-1,-2))*valid).sum()/valid.sum().clamp_min(1)

def chain_coordination(local,teacher,valid):
    """Actual bone directions and angular coordination, original GT timing.

    Knee-to-ankle is supervised relative to the knee, not by moving the entire
    leg at the hip. Both sides share the same motion reference and valid mask.
    """
    edges=((1,4),(4,7),(7,10),(2,5),(5,8),(8,11))
    a=torch.stack([F.normalize(local[:,v]-local[:,u],dim=-1,eps=1e-6) for u,v in edges],1)
    b=torch.stack([F.normalize(teacher[:,v]-teacher[:,u],dim=-1,eps=1e-6) for u,v in edges],1).detach()
    pose=g.robust(a-b,.25).mean((-1,-2))
    result=(pose*valid).sum()/valid.sum().clamp_min(1)
    if len(a)>1:
        pair=valid[1:]*valid[:-1]
        velocity=g.robust((a[1:]-a[:-1])-(b[1:]-b[:-1]),.05).mean((-1,-2))
        result=result+.25*(velocity*pair).sum()/pair.sum().clamp_min(1)
    return result
