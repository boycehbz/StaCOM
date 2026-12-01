"""Small stance tolerance with growing penalties, never a fixed-foot projection.

Targets and phase gates are detached. The same ground-relative material points
are used in training and final refinement. The latter changes leg angles only;
it cannot teleport a foot or move the root to satisfy this objective.
"""
import math
import torch
import torch.nn.functional as F
from mix.motion.gait.walkpredict import mean, robust
from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS

WEIGHTS = dict(support_slide=3., support_anchor=3., gt_plan_velocity=1.,
               gt_swing_rotation_velocity=2., gt_swing_rotation_acceleration=1.)


def enabled(model):
    return getattr(model, 'v3_plan_authority_settings', {}).get('bounded_stance', False)


def markers(world):
    return world[:, :, [60, 61, 62, 63, 64, 65]].reshape(*world.shape[:2], 2, 3, 3)


@torch.no_grad()
def reference(points, plan, valid, transition_frames=3, landing_goals=None, landing_radius=.05):
    """Each stance starts at observed touchdown, not a displaced plan landing.

    A short ramp engages/disengages within SUPPORT only. Swing is exactly free.
    Anchors stay constant for the event; no resetting each frame to hide drift.
    """
    state = plan['state'].detach().argmax(-1)
    anchors = points.detach().clone()
    gate = torch.zeros_like(valid[..., None].expand(*valid.shape, 2))
    segment = torch.full_like(state, -1)
    for b in range(len(valid)):
        n = int(valid[b].sum())
        for s in (0, 1):
            support = (state[b, :n, s] == 0) & (valid[b, :n] > .5)
            starts = torch.where(support & ~F.pad(support[:-1], (1, 0), value=False))[0]
            for a in starts.tolist():
                z = a + 1
                while z < n and bool(support[z]):
                    z += 1
                anchor = points[b, a, s].detach().clone()
                if landing_goals is not None:
                    from mix.motion.gait.landing_target import event_at_support_start
                    k = event_at_support_start(plan['book_table'], b, s, a, n)
                    if k is not None:
                        goal = landing_goals[b, k]
                        delta = goal[[0, 2]] - points[b, a, s].detach().mean(0)[[0, 2]]
                        length = delta.norm()
                        anchor[:, [0, 2]] += delta * (1 - landing_radius / length.clamp_min(landing_radius))
                anchors[b, a:z, s] = anchor
                gate[b, a:z, s] = 1.
                segment[b, a:z, s] = a
                t = torch.arange(z-a, device=valid.device, dtype=valid.dtype)
                if a > 0:
                    gate[b, a:z, s] *= ((t+1)/transition_frames).clamp_max(1)
                if z < n:
                    gate[b, a:z, s] *= ((z-a-t)/transition_frames).clamp_max(1)
    return dict(anchors=anchors, gate=gate.detach(), segment=segment)


def excess_cost(distance, allowance, scale, profile='steep'):
    # Zero cost within the allowance; unbounded increasing force outside it.
    # Unlike a linear far-field robust loss, a large miss cannot saturate.
    excess = F.relu(distance-allowance) / scale
    if profile == 'balanced':
        # Keep a growing, unbounded force while preventing a few very noisy
        # training poses from consuming the shared generator's whole gradient.
        return robust(excess, 1.) + .05*excess.square()
    return excess.square() + .25*excess.pow(3)


def costs(points, ref, fps=30., radius=.01, speed_allowance=.05, profile='steep'):
    horizontal = points[..., [0, 2]]
    drift = (horizontal-ref['anchors'][..., [0, 2]]).norm(dim=-1)
    anchor = excess_cost(drift, radius, .03, profile).mean(-1)
    speed = torch.zeros_like(ref['gate'])
    pair_gate = torch.zeros_like(ref['gate'])
    if points.shape[1] > 1:
        same = (ref['segment'][:, 1:] == ref['segment'][:, :-1]) & (ref['segment'][:, 1:] >= 0)
        pair_gate[:, 1:] = torch.minimum(ref['gate'][:, 1:], ref['gate'][:, :-1])*same
        velocity = (horizontal[:, 1:]-horizontal[:, :-1]).norm(dim=-1)*fps
        speed[:, 1:] = excess_cost(velocity, speed_allowance, .30, profile).mean(-1)
    return dict(anchor=anchor, speed=speed, gate=ref['gate'], pair_gate=pair_gate,
                drift=drift, radius=radius)


def terms(world, plan, valid, fps=30., radius=.01, profile='steep'):
    pts = markers(world)
    ref = reference(pts, plan, valid)
    values = costs(pts, ref, fps, radius, profile=profile)
    return dict(support_anchor=mean(values['anchor'], values['gate']),
                support_slide=mean(values['speed'], values['pair_gate']))


def natural_terms(rotations, teacher, plan, valid):
    """Learn GT joint motion on the plan clock, rather than reward being still.

    All leg joints share the same coherent teacher. Only within-event swing
    derivatives are compared, avoiding template/stance splice discontinuities.
    No velocity or acceleration is driven to zero.
    """
    actor = rotations[:, :, list(LEG_ROTATIONS)]
    goal = teacher['rotations'][:, :, list(LEG_ROTATIONS)].detach()
    side = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], device=rotations.device)
    swing = plan['state'].detach().argmax(-1) != 0
    event = torch.full_like(swing, -1, dtype=torch.long)
    table = plan['book_table']
    for b in range(len(valid)):
        t = torch.arange(valid.shape[1], device=valid.device)
        for k in range(int(table['count'][b])):
            s = int(table['side'][b, k])
            active = (t >= table['start'][b, k]) & (t <= table['end'][b, k]) & swing[b, :, s]
            event[b, active, s] = k
    mask = valid[..., None]*teacher['mask'].detach()*swing
    pair = mask[:, 1:]*mask[:, :-1]*(event[:, 1:] == event[:, :-1])*(event[:, 1:] >= 0)
    a = actor[:, :-1].transpose(-1, -2) @ actor[:, 1:]
    g = goal[:, :-1].transpose(-1, -2) @ goal[:, 1:]
    # Chord distance on SO(3), scaled by a five-degree increment. Stable at 0.
    scale = 8*math.sin(math.radians(5)/2)**2
    velocity = mean((a-g).square().sum((-1, -2))/scale, pair[:, :, side])
    triple = pair[:, 1:]*pair[:, :-1]
    acceleration = mean(((a[:, 1:]-a[:, :-1])-(g[:, 1:]-g[:, :-1])).square().sum((-1, -2))/scale,
                        triple[:, :, side])
    return dict(gt_swing_rotation_velocity=velocity, gt_swing_rotation_acceleration=acceleration)


def solver_cost(model, world, reference_world, valid, landing_goals=None):
    cfg = model.v3_plan_authority_settings
    ref = reference(markers(reference_world), model.last_gait_plan, valid,
                    landing_goals=landing_goals,
                    landing_radius=cfg.get('landing_radius_m', .05))
    values = costs(markers(world), ref, model.motion_fps, cfg.get('stance_radius_m', .01))
    # This cost is inserted only into the existing feet phase, with root fixed.
    # It is an optimization objective with visible residual, not an IK snap.
    return (3*values['anchor']*values['gate']+3*values['speed']*values['pair_gate']).mean(-1)*valid


def correction_continuity(rotations, reference_rotations, valid):
    """Smooth the CORRECTION, preserving the generated swing's own speed."""
    delta = rotations[:, :, list(LEG_ROTATIONS)] @ reference_rotations[:, :, list(LEG_ROTATIONS)].transpose(-1, -2)
    error = delta[:, 1:]-delta[:, :-1]
    score = torch.zeros_like(valid)
    # A phase boundary must not be repaired independently of adjacent frames.
    score[:, 1:] = 2*(error.square().sum((-1,-2))/8).mean(-1)/(math.sin(math.radians(3)/2)**2)*valid[:, 1:]*valid[:, :-1]
    return score
