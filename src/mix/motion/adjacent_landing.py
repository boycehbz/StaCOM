import torch

from mix.motion.contact_gait_guide import ContactGaitGuide

from mix.motion.contact_support import geometry, reduce_channels, robust

from mix.motion.support_guidance import segments

class CenteredSupport(ContactGaitGuide):
    @torch.no_grad()
    def initialize(self, model, reference, data):
        super().initialize(model, reference, data)
        ankles = geometry(model, reference, data)['world'][:, :, [7, 8]][..., [0, 2]]
        self.recentered_support = []
        for event in self.infeasible_support:
            actor, foot, start, end = (event[k] for k in ('actor','foot','start','end'))
            track = ankles[actor,start:end,foot]
            # Balance the correction at both ends of a sliding stance. The
            # guide keeps one world-space target throughout the support phase.
            i,j = divmod(int(torch.cdist(track,track).argmax()),len(track))
            anchor = (track[i]+track[j])/2
            drift = float((track-anchor).norm(dim=-1).max())
            self.target[actor,start:end,foot] = anchor
            self.constraint_mask[actor,start:end,foot] = True
            self.recentered_support.append(dict(event, centered_radius_m=drift))
        self.infeasible_support = []
        # Reconnect neighbouring swing targets and keep the original eligibility tests.
        for event in self.events:
            actor, foot, start, end = (event[k] for k in ('actor','foot','start','end'))
            a = self.target[actor,start-1,foot].clone(); b = self.target[actor,end,foot].clone()
            travel = float((b-a).norm()); event['planned_travel_m'] = travel
            u = torch.linspace(0,1,end-start+2,device=a.device,dtype=a.dtype)
            blend = u**3*(10-15*u+6*u**2)
            self.target[actor,start-1:end+1,foot] = a+(b-a)*blend[:,None]
            eligible = travel <= .65 and event['duration_s'] >= .20
            self.constraint_mask[actor,start:end,foot] = eligible
            lift = .05 if travel>=.05 and event['duration_s']>=.20 else .015
            event['target_lift_m'] = lift
            self.height[actor,start:end,foot] = .002+lift*torch.sin(torch.pi*u[1:-1]).square()

class PelvisLanding(CenteredSupport):
    preserve_stride = False

    @torch.no_grad()
    def initialize(self, model, reference, data):
        # DriftGuide matches the old anchors at the next node. Match its unmodified
        # anchors, then recompute the pelvis-relative placement for this endpoint.
        if self.initialized:
            self.target = self.base_target
        super().initialize(model, reference, data)
        self.base_target = self.target.clone()
        world = geometry(model, reference, data)['world'][..., [0, 2]]
        self.adjustments = []
        for actor in range(len(world)):
            count = int(data['frame_valid'][actor].sum())
            root = world[actor, :count, 0]
            for foot in (0, 1):
                support = segments(self.stance[actor, :count, foot].cpu().numpy())
                for i, (start, end) in enumerate(support):
                    if i == 0 or not self.constraint_mask[actor, start, foot]:
                        continue
                    previous_end = support[i - 1][1]
                    # Average predicted pelvis location while this foot bears weight.
                    # Preserve the generated width. Move only along the local path.
                    travel = root[start:end].mean(0) - root[previous_end-1]
                    direction = travel / travel.norm().clamp_min(1e-6)
                    activity = ((travel.norm() - .06) / .12).clamp(0, 1)
                    anchor = self.target[actor, start, foot].clone()
                    hip_offset = (world[actor,start:end,foot+1] - root[start:end]).mean(0)
                    desired = root[start:end].mean(0) + hip_offset
                    shift = ((desired-anchor) @ direction).clamp(-.28, .28) * activity * direction
                    samples = torch.linspace(1, 0, 33, device=root.device)[:, None]
                    candidates = anchor + samples * shift
                    trace = world[actor, start:end, foot+7]
                    feasible = torch.cdist(candidates, trace).amax(-1) <= .35001
                    left = self.target[actor, previous_end-1, foot]
                    feasible &= (candidates-left).norm(dim=-1) <= .65
                    if i+1 < len(support):
                        right = self.target[actor, support[i+1][0], foot]
                        feasible &= (candidates-right).norm(dim=-1) <= .65
                    if self.preserve_stride:
                        # Keep at least 65% of the original stride along its
                        # intended direction, on both sides of this landing.
                        original = self.base_target[actor,start,foot]
                        incoming = original - self.base_target[actor,previous_end-1,foot]
                        feasible &= ((candidates-left) @ incoming) >= .65*incoming.square().sum()-1e-7
                        if i+1 < len(support):
                            outgoing = right-original
                            feasible &= ((right-candidates) @ outgoing) >= .65*outgoing.square().sum()-1e-7
                    if feasible.any():
                        chosen = candidates[feasible][0]
                        self.target[actor,start:end,foot] = chosen
                        self.adjustments.append(dict(actor=actor, foot=foot, start=start, end=end,
                            forward_cm=float((chosen-anchor) @ direction)*100))
        long_step_boundaries = set()
        transition_weight = torch.zeros_like(self.height)
        for event in self.events:
            actor, foot, start, end = (event[k] for k in ('actor', 'foot', 'start', 'end'))
            a = self.target[actor,start-1,foot].clone()
            b = self.target[actor,end,foot].clone()
            u = torch.linspace(0, 1, end-start+2, device=a.device, dtype=a.dtype)
            travel = float((b-a).norm())
            progress = u**3*(10-15*u+6*u**2)
            if travel > .65:
                # Ease into and out of a long step, spreading horizontal
                # travel across the middle instead of peaking at mid-swing.
                ramp = .20
                middle = (u-ramp/2)/(1-ramp)
                progress = torch.where(u < ramp, u.square()/(2*ramp*(1-ramp)), middle)
                progress = torch.where(u > 1-ramp, 1-(1-u).square()/(2*ramp*(1-ramp)), progress)
                if event['duration_s'] >= .20:
                    long_step_boundaries.update(((actor, foot, start-1), (actor, foot, end)))
                    # Follow the planned change in foot velocity across the swing.
                    # Fade the constraint over the adjacent planted frames.
                    lo = max(0, start-4)
                    hi = min(transition_weight.shape[1], end+4)
                    frames = torch.arange(lo, hi, device=a.device)
                    distance = torch.maximum(start-1-frames, frames-end).clamp_min(0)
                    weight = (1 + torch.cos(torch.pi*distance/4)) / 2
                    window = transition_weight[actor,lo:hi,foot]
                    window.copy_(torch.maximum(window, weight.to(window)))
            self.target[actor,start-1:end+1,foot] = a + (b-a)*progress[:, None]
            event['planned_travel_m'] = travel
            self.constraint_mask[actor,start:end,foot] = event['duration_s'] >= .20
            lift = .05 if travel >= .05 and event['duration_s'] >= .20 else .015
            self.height[actor,start:end,foot] = .002 + lift*torch.sin(torch.pi*u[1:-1]).square()
            event['target_lift_m'] = lift
        guided_triplet = self.constraint_mask[:,:-2] & self.constraint_mask[:,1:-1] & self.constraint_mask[:,2:]
        self.swing_acceleration_weight = transition_weight[:,1:-1] * guided_triplet
        self.swing_acceleration_target = self.target.diff(n=2, dim=1)
        self.has_long_swing = bool(long_step_boundaries)
        self.long_step_support = torch.zeros_like(self.stance)
        touchdown_frame = torch.zeros_like(self.stance, dtype=torch.long)
        for actor in range(len(self.stance)):
            for foot in (0, 1):
                for start, end in segments(self.stance[actor,:,foot].cpu().numpy()):
                    if (actor, foot, start) in long_step_boundaries or (actor, foot, end-1) in long_step_boundaries:
                        self.long_step_support[actor,start:end,foot] = True
                        touchdown_frame[actor,start:end,foot] = start
        self.touchdown_times, segment = torch.unique(touchdown_frame.transpose(1, 2), return_inverse=True)
        # Each touchdown receives gradients from a whole support interval.
        # A matrix reduction avoids atomic scatter-adds into repeated frames.
        self.touchdown_weights = torch.nn.functional.one_hot(
            segment, num_classes=len(self.touchdown_times)).to(reference)

    def loss(self, state, valid, original, stance):
        cost = super().loss(state, valid, original, stance)
        planted = self.long_step_support & self.constraint_mask
        if getattr(self, 'released_support', None) is not None:
            planted = planted & ~self.released_support
        foot = state['foot_markers'].mean(-2)[..., [0, 2]]
        landing = foot.index_select(1, self.touchdown_times).transpose(1, 2)
        touchdown = (self.touchdown_weights @ landing).transpose(1, 2)
        drift = (foot-touchdown).norm(dim=-1)
        if self.has_long_swing and getattr(self, 'final_flow_node_v53', False):
            weight = self.swing_acceleration_weight * valid[:,:-2,None] * valid[:,1:-1,None] * valid[:,2:,None]
            release = getattr(self, 'released_support', None)
            if release is not None:
                weight = weight.masked_fill(release[:,:-2] | release[:,1:-1] | release[:,2:], 0)
            acceleration_error = (foot.diff(n=2, dim=1) - self.swing_acceleration_target).norm(dim=-1)
            cost = cost + 8*reduce_channels(robust((acceleration_error-.008).clamp_min(0)/.012), weight)
        return cost + 16*reduce_channels(robust((drift-.03).clamp_min(0)/.025), planted*valid[...,None])

    def metadata(self):
        long_steps = [(e['actor'], e['foot'], e['start'], e['end']) for e in self.events
                      if e['planned_travel_m'] > .65 and e['duration_s'] >= .20]
        return dict(super().metadata(), pelvis_landing_adjustments=self.adjustments,
                    recentered_support=self.recentered_support,
                    long_swing_lift_intervals=long_steps, long_swing_path_intervals=long_steps,
                    swing_transition_acceleration=True, preserve_adjacent_stride=self.preserve_stride)

class AdjacentLanding(PelvisLanding):
    preserve_stride = True

    def check_feedback(self, model, original_next, guided_next, data, start, steps, guide, limit=.02):
        from mix.motion.feasible import bounded_feedback
        if start != steps:
            return bounded_feedback(model, original_next, guided_next, data, start, steps, self, limit)
        from mix.motion.landing_collision import final_feedback
        return final_feedback(model, original_next, guided_next, data, steps, self, limit)
