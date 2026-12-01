import math

import torch

import torch.nn.functional as F

from mix.motion.gait.walkpredict import robust

def enabled(model):
    return (getattr(model, 'v3_plan_authority_enabled', False) and
            getattr(model, 'v3_plan_authority_settings', {}).get('phase_foot_repair', False))

def physical_terms(heights, sole, state, tolerance=.01, toe_tolerance=.005):
    """Return unmasked per-foot costs; callers select the detached plan phase.

    heights: B,T,2,3 above the ground (big toe, small toe, heel).
    Anatomical marker offsets are not the mesh sole. The mesh sole must also
    reach the ground, so flattening an airborne foot cannot count as landing.
    """
    support = (state.detach().argmax(-1) == 0).to(heights)
    swing = 1 - support
    baseline = heights.new_tensor([.005, .005, .015])
    markers = robust(F.relu((heights-baseline).abs()-tolerance), .03).mean(-1)
    sole_ground = robust(F.relu(sole.abs()-tolerance), .03)
    # Relative orientation must differentiate BOTH endpoints. Detaching one
    # would create a false common-translation gradient even though translating
    # the whole foot does not change its pitch. Grounding is handled above.
    heel_error = heights[..., 2] - heights[..., :2].mean(-1) - .01
    flat = robust(F.relu(heel_error.abs()-tolerance), .025)
    # In swing a modest toe-down pitch remains allowed. This is orientation,
    # not an absolute height target: whole-foot translation has zero gradient.
    toe_up = robust(F.relu(heights[..., :2]-heights[..., 2:3]-toe_tolerance), .025).mean(-1)
    return dict(markers=markers, sole=sole_ground, flat=flat, toe_up=toe_up,
                support=support, swing=swing)

def solver_cost(model, heights, sole, state, phase):
    from mix.motion.refinement.foot_landing_repair import settings
    cfg = settings(model)
    terms = physical_terms(heights, sole, state, cfg.landing_tolerance_m, cfg.toe_tolerance_m)
    # Include stance in BODY scoring too: lifting the pelvis must account for
    # the consequences for each support foot, before the feet-only pass.
    cost = cfg.landing_weight * ((terms['markers']+terms['sole'])*terms['support']).mean(-1)
    cost = cost + cfg.pitch_weight * (terms['flat']*terms['support']).mean(-1)
    if phase == 'feet':
        cost = cost + cfg.pitch_weight * (terms['toe_up']*terms['swing']).mean(-1)
    elif phase == 'body':
        # Body correction must still prioritize collision and its own root
        # constraints. Complete per-foot landing in the root-fixed feet pass.
        cost = cost * model.v3_plan_authority_settings.get('body_landing_scale',1.)
    return cost

def repair_strength(heights, sole, state, valid):
    """Bounded extra correction range only around visibly failed stance.

    Read the fixed generated reference once, never let a candidate enlarge
    its own range. Blend over seven frames to avoid a hard phase-boundary jump.
    """
    support = (state.detach().argmax(-1) == 0).to(heights)
    excess = torch.maximum(F.relu(heights[..., 2]-.04), F.relu(sole-.025))
    strength = (excess/.06).clamp(0, 1)*support*valid[..., None]
    padded = F.pad(strength.transpose(1, 2), (3, 3), mode='replicate')
    return F.avg_pool1d(padded, 7, stride=1).transpose(1, 2).detach()

def trust_bounds(bound, strength, cfg):
    bound = bound.expand(*strength.shape[:2], 52, 1).clone()
    # Increase only from the configured range, capped at the repair settings'
    # validated anatomical limits. Root/spine/hand bounds remain unchanged.
    for side in (0, 1):
        for ids, original, ceiling in (([1+side, 4+side], cfg.leg_trust_deg, 20.),
                                       ([7+side], cfg.ankle_trust_deg, 35.),
                                       ([10+side], cfg.toe_trust_deg, 20.)):
            extra = max(0., ceiling-original)
            bound[:, :, ids, 0] = math.radians(original) + math.radians(extra)*strength[..., side, None]
    return bound

def height_compensation_strength(sole, target, valid):
    """Read once AFTER body correction, before a root-fixed feet pass.

    Both swing and stance need compensation when the body phase changes their
    height. The target remains the fixed plan and total anatomical caps remain
    unchanged; feet iterations cannot increase their own correction budget.
    """
    error = (sole.detach()-target.detach()).abs()
    strength = ((error-.01)/.04).clamp(0,1)*valid[...,None]
    return F.avg_pool1d(F.pad(strength.transpose(1,2),(3,3),mode='replicate'),7,1).transpose(1,2)
