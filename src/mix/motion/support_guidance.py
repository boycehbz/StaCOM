import math

import numpy as np

import torch

from torch.nn import functional as F

from mix.motion.contact_support import geometry

from mix.motion.objectives.raw_constraints import robust, reduce_channels

VERSION = 'predicted_phase_support_guidance_v3'

def segments(mask):
    """Half-open contiguous true runs (also handles empty/padded clips)."""
    padded = np.pad(np.asarray(mask, dtype=bool), (1, 1))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))

def segment_metrics(xz, mask):
    rows = []
    for start, end in segments(mask):
        path = np.asarray(xz)[start:end]
        travel = float(np.linalg.norm(np.diff(path, axis=0), axis=-1).sum())
        displacement = float(np.linalg.norm(path[-1]-path[0]))
        rows.append(dict(start=start, end=end, frames=end-start,
            max_anchor_deviation_m=float(np.linalg.norm(path-path[0],axis=-1).max()),
            cumulative_travel_m=travel, net_displacement_m=displacement,
            excess_path_m=max(0.,travel-displacement)))
    return rows

class SupportGuide:
    def __init__(self, fps=15.):
        self.fps = float(fps)
        self.reset()

    def reset(self):
        self.initialized = False
        self.shared_plan_v50 = False
        for name in ('root_correction_spent_v49', 'root_correction_calls_v49'):
            if hasattr(self, name):
                delattr(self, name)
        self.events = []
        self.infeasible_support = []
        self.object_reference = None

    @torch.no_grad()
    def initialize(self, model, reference, data):
        if self.initialized:
            return
        if getattr(model, 'shared_plan_v50_enabled', False):
            from mix.motion.shared_plan import initialize_guide
            initialize_guide(self, model, reference, data)
            return
        state = geometry(model, reference, data)
        self.data = data
        self.object_reference = self.object_depth(state)
        phase = model.last_gait_plan['state'].detach().argmax(-1)
        valid = data['frame_valid'].bool()
        if model.mix_actor is not None:
            valid = valid.clone(); valid[1-model.mix_actor] = False
        self.stance = (phase == 0) & valid[..., None]
        ankle = state['world'][:, :, [7,8]][..., [0,2]]
        self.target = ankle.clone()
        self.height = torch.full_like(state['sole'], .002)
        self.swing_mask = torch.zeros_like(self.stance)
        self.constraint_mask = torch.zeros_like(self.stance)
        self.reference_root = state['world'][:, :, 0].clone()
        self.reference_translation = reference[...,322:325].clone()
        self.reference_ankle = ankle.clone()
        self.reference_sole = state['sole'].clone()
        for b in range(len(phase)):
            for h in (0,1):
                n = int(valid[b].sum())
                for start,end in segments(self.stance[b,:n,h].cpu().numpy()):
                    # Stay near the predicted touchdown. A three-frame median
                    # resists isolated noise without recentering on later slide.
                    anchor = ankle[b,start:min(end,start+3),h].median(0).values
                    self.target[b,start:end,h] = anchor
                    drift=float((ankle[b,start:end,h]-anchor).norm(dim=-1).max())
                    # A planted foot cannot follow a metre of root travel.
                    # Do not solve missing events by cranking joint rotations.
                    if drift <= .35:
                        self.constraint_mask[b,start:end,h] = True
                    else:
                        self.infeasible_support.append(dict(actor=b,foot=h,start=start,end=end,
                            raw_anchor_drift_m=drift,reason='support_incompatible_with_generated_travel'))
                for start,end in segments((~self.stance[b,:n,h]).cpu().numpy()):
                    # Truncated windows do not establish both takeoff and
                    # touchdown: retain their raw lift and don't invent a step.
                    if start == 0 or end >= n:
                        self.height[b,start:end,h] = state['sole'][b,start:end,h].clamp_min(.002)
                        continue
                    left,right = start-1,end
                    duration = (right-left)/self.fps
                    a,z = self.target[b,left,h],self.target[b,right,h]
                    travel = float((z-a).norm())
                    u = torch.linspace(0,1,right-left+1,device=reference.device,dtype=reference.dtype)
                    blend = 10*u**3-15*u**4+6*u**5
                    self.target[b,left:right+1,h] = a[None]+blend[:,None]*(z-a)[None]
                    # Finite ascent/descent, zero vertical velocity at ends.
                    # Tiny or one-frame windows cannot reliably execute a step.
                    lift = .05 if travel >= .05 and duration >= .20 else .015
                    self.height[b,left:right+1,h] = .002+lift*torch.sin(math.pi*u).square()
                    self.swing_mask[b,start:end,h] = True
                    if travel <= .65 and duration >= .20:
                        self.constraint_mask[b,start:end,h] = True
                    self.events.append(dict(actor=b,foot=h,start=start,end=end,
                        duration_s=duration,planned_travel_m=travel,target_lift_m=lift))
        self.initialized = True

    def object_depth(self, state):
        if 'collision_grid' not in self.data:
            return None
        from utils.distance import query_distance
        world=state['world'];points=[];radii=[]
        for a,b,r in ((0,9,.10),(1,4,.06),(2,5,.06)):
            for u in (.25,.5,.75):
                points.append((1-u)*world[:,:,a]+u*world[:,:,b]);radii.append(r)
        points=torch.stack(points,-2)
        frame=self.data['motion_frame']
        local=torch.einsum('btji,btvj->btvi',frame[...,:3,:3],points-frame[...,:3,3][:,:,None])
        distance,reliable=query_distance(local,self.data)
        return F.relu(points.new_tensor(radii)-distance-.003)*reliable

    def loss(self, state, valid, original, stance):
        ankles = (state['foot_markers'].mean(-2)[...,[0,2]] if self.shared_plan_v50
                  else state['world'][:, :, [7,8]][..., [0,2]])
        enabled=self.constraint_mask.to(valid)
        swing = (1-self.stance.to(valid))*valid[...,None]*enabled
        lift_enabled = getattr(self, 'swing_lift_mask', self.constraint_mask).to(valid)
        lift_swing = (1-self.stance.to(valid))*valid[...,None]*lift_enabled
        support = self.stance.to(valid)*valid[...,None]*enabled
        if getattr(self, 'released_support', None) is not None:
            support = support.masked_fill(self.released_support, 0)
        error = (ankles-self.target).norm(dim=-1)
        # The 20cm is an acceptance ceiling, not a preferred amount of slide.
        anchor = 9*reduce_channels(robust(error/.04),support)
        barrier = 30*reduce_channels(robust(F.relu(error-.18)/.02),support)
        travel = 4*reduce_channels(robust(error/.05),swing)
        lift = 12*reduce_channels(robust((state['sole']-self.height)/.015),lift_swing)
        velocity = torch.diff(ankles,dim=1)
        target_velocity = torch.diff(self.target,dim=1)
        pair = (valid[:,1:]*valid[:,:-1])[...,None]*enabled[:,1:]*enabled[:,:-1]
        continuity = 2*reduce_channels(robust((velocity-target_velocity).norm(dim=-1)/.015),pair)
        fallback=reduce_channels(robust((state['sole']-original['sole'].clamp_min(.002))/.03),
            (valid[...,None]-stance)*(1-lift_enabled))
        object_guard=ankles.sum()*0
        if self.object_reference is not None:
            object_guard=30*reduce_channels(robust(F.relu(
                self.object_depth(state)-self.object_reference.clamp_min(.005))/.01),valid)
        # Do not hide back-and-forth motion with low net displacement.
        # Per-frame stationary cost already exists; this adds whole-run drift.
        return anchor+barrier+travel+lift+continuity+fallback+object_guard

    @torch.no_grad()
    def bound_translation(self, reference, translation):
        # Absolute budget over all guided endpoints, not a fresh 6cm per call.
        offset = reference[...,322:325]-self.reference_translation
        total = (offset+translation)[..., [0,2]].clamp(-.06,.06)
        translation[..., [0,2]] = total-offset[..., [0,2]]
        translation[..., [0,2]] *= self.constraint_mask.any(-1)[...,None]

    def metadata(self):
        if hasattr(self, 'root_correction_spent_v49'):
            result = self._metadata()
            result.pop('root_xz_limit_from_first_endpoint_m')
            result.update(root_correction_version='v49_continuous_current_endpoint',
                root_guide_cumulative_xz_budget_m=.06,
                root_guide_per_endpoint_xz_budget_m=.02,
                root_guide_spent_per_actor_m=self.root_correction_spent_v49.flatten().tolist(),
                root_guide_calls=self.root_correction_calls_v49,
                old_endpoint_attraction=False, correction_transition_frames=9)
            return result
        return self._metadata()

    def _metadata(self):
        return dict(shared_plan_v50=self.shared_plan_v50,target_source='root_conditioned_plan' if self.shared_plan_v50 else 'generated_ankles',version=VERSION,initialized=self.initialized,physical_fps=self.fps,
            new_events_added=0,phase_source='shared_network_plan_committed_at_75pct_flow' if self.shared_plan_v50 else 'network_at_first_guided_endpoint',
            anchors_persistent_across_flow_steps=True,events=self.events,
            infeasible_support=self.infeasible_support,
            object_guard='torso/thigh sphere samples, reliable mesh SDF' if self.object_reference is not None else 'unavailable',
            support_slip_acceptance_m=.20,root_xz_limit_from_first_endpoint_m=.06)

    @torch.no_grad()
    def metrics(self, model, motion, data):
        state = geometry(model,motion,data)
        ankle = state['world'][:,:, [7,8]][..., [0,2]].cpu().numpy()
        sole = state['sole'].cpu().numpy()
        valid = data['frame_valid'].cpu().numpy().astype(bool)
        rows=[]
        for b in range(len(ankle)):
            for h in (0,1):
                stance=self.stance[b,:,h].cpu().numpy() & valid[b]
                runs=segment_metrics(ankle[b,:,h],stance)
                events=[]
                for event in self.events:
                    if (event['actor'],event['foot']) != (b,h):continue
                    s,e=event['start'],event['end']
                    peak=float(sole[b,s:e,h].max())
                    land=float(sole[b,e,h])
                    stable=sole[b,e:min(e+3,len(sole[b])),h]
                    events.append(dict(event,peak_sole_height_m=peak,touchdown_sole_height_m=land,
                        landed_first3_within1cm=bool((np.abs(stable)<=.01).all()),
                        actual_travel_m=float(np.linalg.norm(ankle[b,e,h]-ankle[b,s-1,h])),
                        actual_lift_and_land=bool(peak>=.03 and abs(land)<=.01)))
                rows.append(dict(actor=b,foot=h,stance_segments=runs,swing_events=events,
                    stance_max_deviation_m=max((r['max_anchor_deviation_m'] for r in runs),default=0),
                    stance_cumulative_travel_m=sum(r['cumulative_travel_m'] for r in runs),
                    stance_excess_path_m=sum(r['excess_path_m'] for r in runs),
                    stance_sole_abs_mean_m=float(np.abs(sole[b,stance,h]).mean()) if stance.any() else None,
                    penetration_max_m=float(np.maximum(-sole[b,valid[b],h],0).max()) if valid[b].any() else None,
                    support_violations_over20cm=sum(r['max_anchor_deviation_m']>.20 for r in runs)))
        return rows
