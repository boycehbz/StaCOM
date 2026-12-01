from contextlib import contextmanager

import math

import torch

from mix.motion.idle_stability import IdleStabilityGuide

from mix.motion.support_guidance import segments

from mix.motion.root_continuity import RootCorrection

VERSION = 'v49_live_support_completed_flow_guard'

class DriftRootCorrection(RootCorrection):
    def apply(self, variable):
        result = super().apply(variable)
        xz = result[..., [0, 2]]
        # The old per-coordinate box permitted sqrt(2)*2cm horizontally.
        # Match the future guard's Euclidean budget without scaling limb
        # corrections (which would destroy contact and swing clearance).
        xz = xz*(self.remaining/xz.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1)
        return torch.cat((xz[..., :1], result[..., 1:2], xz[..., 1:]), -1)

@contextmanager
def preserve_predictions(model):
    names = [n for n in vars(model) if n.startswith('last_') or n == '_v23_shared_root_override']
    saved = {n: getattr(model, n) for n in names}
    try:
        yield
    finally:
        for n in list(vars(model)):
            if n.startswith('last_') and n not in saved:
                delattr(model, n)
        for n, v in saved.items():
            setattr(model, n, v)

def root_delta(a, b, valid):
    """Maximum per-actor/per-frame horizontal endpoint change, in metres."""
    value = (a[..., 322:325]-b[..., 322:325])[..., [0, 2]].norm(dim=-1)
    return float((value*valid).amax())

@torch.no_grad()
def complete_flow(model, x, data, start, steps):
    from model.backbone import NewMotionModel
    from mix.motion.shape import apply_identity
    with preserve_predictions(model):
        for i in range(start, steps):
            t = x.new_full((len(x),), 1-i/steps)
            x = x-model._predict_velocity(x, data, t)/steps
        result = NewMotionModel._decode_motion(model, x, frame_valid=data['frame_valid'])
        return apply_identity(result, data) if model.canonical_neutral_shape else result

@torch.no_grad()
def bounded_feedback(model, original_next, guided_next, data, start, steps, limit=.02):
    """Backtrack a guided integration update against its full future effect.

At each guide node both branches complete the remaining Flow unguided. By
telescoping these comparisons, three accepted updates can change the final
root by at most 3*2cm from the same seed's unguided completion. This does not
claim that the reference root is correct or freeze its temporal movement.
"""
    baseline = complete_flow(model, original_next, data, start, steps)
    valid = data['frame_valid']
    if getattr(model, 'mix_actor', None) is not None:
        valid = valid.clone(); valid[1-model.mix_actor] = 0
    alpha = 1.
    trials = []
    for _ in range(4):
        candidate = original_next+alpha*(guided_next-original_next)
        final = complete_flow(model, candidate, data, start, steps)
        delta = root_delta(final, baseline, valid)
        trials.append(dict(scale=alpha, final_root_change_m=delta))
        if math.isfinite(delta) and delta <= limit+1e-6:
            return candidate, dict(scale=alpha, accepted=True, limit_m=limit, trials=trials)
        alpha *= max(.05, min(.5, .8*limit/max(delta, 1e-8))) if math.isfinite(delta) else .1
    return original_next, dict(scale=0., accepted=False, limit_m=limit, trials=trials)

class DriftGuide(IdleStabilityGuide):
    """Refresh the execution clock while retaining matched touchdown anchors."""
    def reset(self):
        super().reset()
        self.clock_refreshes = []

    @torch.no_grad()
    def initialize(self, model, reference, data):
        if not self.initialized:
            super().initialize(model, reference, data)
            return
        from mix.motion.contact_support import geometry
        state = geometry(model, reference, data)
        phase = model.last_gait_plan['state'].detach().argmax(-1)
        valid = self.stability_valid.bool()
        stance = (phase == 0) & valid[..., None]
        old_stance, old_target = self.stance, self.target
        ankle = state['world'][:, :, [7, 8]][..., [0, 2]]
        self.stance = stance
        self.target = ankle.clone()
        self.height = torch.full_like(state['sole'], .002)
        self.swing_mask = torch.zeros_like(stance)
        self.constraint_mask = torch.zeros_like(stance)
        self.events, self.infeasible_support = [], []
        reused = 0
        for b in range(len(stance)):
            n = int(valid[b].sum())
            for h in (0, 1):
                previous = segments(old_stance[b, :n, h].cpu().numpy())
                current = segments(stance[b, :n, h].cpu().numpy())
                # One-to-one interval matches prevent one old anchor from
                # being reused across two different actual touchdown events.
                choices = []
                for ci, (s, e) in enumerate(current):
                    for pi, (a, z) in enumerate(previous):
                        overlap = max(0, min(e, z)-max(s, a))
                        iou = overlap/max(1, max(e, z)-min(s, a))
                        if iou >= .25:
                            choices.append((iou, ci, pi))
                matches, used = {}, set()
                for _, ci, pi in sorted(choices, reverse=True):
                    if ci not in matches and pi not in used:
                        matches[ci] = pi; used.add(pi)
                for ci, (s, e) in enumerate(current):
                    if ci in matches:
                        a, z = previous[matches[ci]]
                        anchor = old_target[b, a:z, h].median(0).values
                        reused += 1
                    else:
                        anchor = ankle[b, s:min(e, s+3), h].median(0).values
                    self.target[b, s:e, h] = anchor
                    drift = float((ankle[b, s:e, h]-anchor).norm(dim=-1).max())
                    if drift <= .35:
                        self.constraint_mask[b, s:e, h] = True
                    else:
                        self.infeasible_support.append(dict(actor=b, foot=h, start=s, end=e,
                            raw_anchor_drift_m=drift, reason='support_incompatible_with_generated_travel'))
                for s, e in segments((~stance[b, :n, h]).cpu().numpy()):
                    if s == 0 or e >= n:
                        self.height[b, s:e, h] = state['sole'][b, s:e, h].clamp_min(.002)
                        continue
                    left, right = s-1, e
                    duration = (right-left)/self.fps
                    a, z = self.target[b, left, h], self.target[b, right, h]
                    travel = float((z-a).norm())
                    u = torch.linspace(0, 1, right-left+1, device=reference.device, dtype=reference.dtype)
                    blend = 10*u**3-15*u**4+6*u**5
                    self.target[b, left:right+1, h] = a[None]+blend[:, None]*(z-a)[None]
                    lift = .05 if travel >= .05 and duration >= .20 else .015
                    self.height[b, left:right+1, h] = .002+lift*torch.sin(math.pi*u).square()
                    self.swing_mask[b, s:e, h] = True
                    if travel <= .65 and duration >= .20:
                        self.constraint_mask[b, s:e, h] = True
                    self.events.append(dict(actor=b, foot=h, start=s, end=e,
                        duration_s=duration, planned_travel_m=travel, target_lift_m=lift))
        self.clock_refreshes.append(dict(changed_foot_frames=int((stance != old_stance).sum()),
            reused_support_anchors=reused, infeasible_segments=len(self.infeasible_support)))

    def metadata(self):
        value = super().metadata()
        value.update(version=VERSION, phase_source='current_network_at_each_guided_endpoint',
            clock_refreshes=self.clock_refreshes, root_future_guard=True,
            root_future_change_limit_per_node_m=.02, root_future_change_limit_total_m=.06,
            anchors_persistent_across_flow_steps='matched same-foot support intervals')
        return value
