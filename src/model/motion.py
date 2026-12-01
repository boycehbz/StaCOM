"""MIX motion network with shared actor weights, partner interaction and hand feedback."""
import math
import torch.nn.functional as F
from utils.foot_geometry import raw_rotations
from utils.rotation_conversions import axis_angle_to_matrix, matrix_to_rotation_6d
from mix.motion.objectives.raw_constraints import contact_geometry, contact_targets
from contextlib import contextmanager

import torch

from torch import nn

from model.interaction import PartnerBlock

from model.planner import StructuredDoubleMotionModel

class PresencePartnerBlock(PartnerBlock):
    single_observed_actor = False

    def forward(self, x, y=None, emb=None, key_padding_mask=None,
                obj_features=None, use_cross_attention=True):
        if not self.single_observed_actor:
            return super().forward(x, y, emb, key_padding_mask, obj_features,
                                   use_cross_attention)
        mask = self.frame_mask
        result = self.base(x, y=None, emb=emb,
            key_padding_mask=(mask < .5) if mask is not None else key_padding_mask,
            obj_features=obj_features, use_cross_attention=False)
        return result if mask is None else result * mask[..., None]

class MixedMotionModel(StructuredDoubleMotionModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.blocks = nn.ModuleList([PresencePartnerBlock(b.base) for b in self.blocks])
        self.mix_actor = None
        # A local module hook avoids changing any imported implementation.
        self.partner_plan.register_forward_hook(self._presence_plan)

    def _presence_plan(self, module, args, output):
        return torch.zeros_like(output) if self.mix_actor is not None else output

    @contextmanager
    def observed_actor(self, actor=None):
        if actor not in (None, 0, 1):
            raise ValueError('Expected both actors or one observed slot 0/1')
        previous = self.mix_actor
        self.mix_actor = actor
        for block in self.blocks:
            block.single_observed_actor = actor is not None
        try:
            yield
        finally:
            self.mix_actor = previous
            for block in self.blocks:
                block.single_observed_actor = previous is not None

def actor_view(value, actor, duplicate=True, batch=2):
    """Gather before reduction. Repetition accommodates legacy pair reducers.

Both gathered rows refer to the SAME observed output and target; therefore
their averaged loss has precisely one actor's weight. No missing output is
read and no gradient can reach it. Pair-only losses are removed explicitly.
"""
    if torch.is_tensor(value) and value.ndim and value.shape[0] == batch:
        selected = value[actor:actor+1]
        return selected.repeat_interleave(2, dim=0) if duplicate else selected
    if isinstance(value, dict):
        return {k: actor_view(v, actor, duplicate, batch) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(actor_view(v, actor, duplicate, batch) for v in value)
    return value

@contextmanager
def observed_plans(model, actor):
    names = ('last_motion_plan', 'last_gait_plan', 'last_plan_gt_teacher', 'last_proposed_plan_v50', 'last_proposed_plan_v49')
    previous = {name: getattr(model, name) for name in names if hasattr(model, name)}
    for name, value in previous.items():
        setattr(model, name, actor_view(value, actor))
    try:
        yield
    finally:
        for name, value in previous.items():
            setattr(model, name, value)


SETTINGS = dict(contact_feedback_deg=15., contact_weight=12.,
    contact_radius_m=.05, contact_scale_m=.03, support_weight=12.,
    support_target_m=.002, support_scale_m=.015, floor_weight=40.,
    guidance_stationary_weight=3., guidance_angular_excess_weight=10.,
    sampling_guidance=True, guidance_iterations=24, guidance_final_iterations=64)
ARM_JOINTS = (16, 18, 20, 17, 19, 21)
GUIDED_JOINTS = (1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 18, 19, 20, 21)


def smooth_correction(value, valid):
    """Five-frame transition for corrections; never edits the contact mask."""
    shape = value.shape
    flat = value.flatten(2).transpose(1, 2)
    flat = F.avg_pool1d(F.pad(flat, (2, 2), mode='replicate'), 5, stride=1)
    result = flat.transpose(1, 2).reshape(shape)
    return result * valid.reshape(*valid.shape, *([1]*(value.ndim-2)))


class ContactSupportModel(MixedMotionModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mix_v2 = dict(SETTINGS, **getattr(kwargs['config'], 'mix_v2', {}))
        # Shared left/right correction law, conditioned on actual geometric
        # residual. Zero output exactly preserves the parent model initially.
        self.hand_feedback_v2 = nn.Sequential(nn.Linear(11, 64), nn.SiLU(),
                                              nn.Linear(64, 9))
        nn.init.zeros_(self.hand_feedback_v2[-1].weight)
        nn.init.zeros_(self.hand_feedback_v2[-1].bias)
        self.feedback_v2_enabled = True
        self.last_guidance_v2 = {}
        self.stability_v4_enabled = bool(getattr(kwargs['config'],'stability_v4_enabled',False))
        self.sampling_stability_v4 = bool(getattr(kwargs['config'],'sampling_stability_v4',False))
        self.idle_support_stability_v42 = bool(getattr(kwargs['config'], 'idle_support_stability_v42', False))
        self.support_training_v3_enabled = bool(getattr(kwargs['config'],'support_training_v3_enabled',False))
        self.sampling_support_guidance_v3 = bool(getattr(kwargs['config'],'sampling_support_guidance_v3',False))
        self.foot_gait_v44_enabled = bool(getattr(kwargs['config'], 'foot_gait_v44_enabled', False))
        self.foot_stability_v47_enabled = bool(getattr(kwargs['config'], 'foot_stability_v47_enabled', False))
        from mix.motion.foot_stability import effective_settings
        self.foot_stability_v47_settings = effective_settings(
            getattr(kwargs['config'], 'foot_stability_v47_settings', {}))
        if self.foot_stability_v47_enabled:
            kwargs['config'].foot_stability_v47_settings = dict(self.foot_stability_v47_settings)
        self.disable_legacy_predicted_support_losses = bool(getattr(
            kwargs['config'], 'disable_legacy_predicted_support_losses', False))
        self.shape_identity_loss_enabled = bool(getattr(kwargs['config'], 'shape_identity_loss_enabled', False))
        self.canonical_neutral_shape = bool(getattr(kwargs['config'], 'canonical_neutral_shape', False))
        self.shared_plan_v50_enabled = bool(getattr(kwargs['config'], 'shared_plan_v50_enabled', False))
        self.root_continuity_v49_enabled = bool(getattr(kwargs['config'], 'root_continuity_v49_enabled', False))
        self.support_pose_training_v51 = bool(getattr(kwargs['config'], 'support_pose_training_v51', False))
        self.sampling_support_pose_v51 = bool(getattr(kwargs['config'], 'sampling_support_pose_v51', False))
        self.repair_v49_enabled = bool(getattr(kwargs['config'], 'repair_v49_enabled', False))
        self.repair_v49_event_arc = bool(getattr(kwargs['config'], 'repair_v49_event_arc', False))
        self.repair_v49_condition_clock = bool(getattr(kwargs['config'], 'repair_v49_condition_clock', False))
        self.drift_training_v49 = bool(getattr(kwargs['config'], 'drift_training_v49', False))
        self.drift_guidance_v49 = bool(getattr(kwargs['config'], 'drift_guidance_v49', False))
        self.feasible_training_v49 = bool(getattr(kwargs['config'], 'feasible_training_v49', False))
        self.feasible_guidance_v49 = bool(getattr(kwargs['config'], 'feasible_guidance_v49', False))
        self.lower_body_collision_v52 = bool(getattr(kwargs['config'], 'lower_body_collision_v52', False))
        self.volume_collision_v53 = bool(getattr(kwargs['config'], 'volume_collision_v53', False))
        self.foot_clearance_v54 = bool(getattr(kwargs['config'], 'foot_clearance_v54', False))
        self.sampling_object_avoidance = bool(getattr(kwargs['config'], 'sampling_object_avoidance', False))
        self.sampling_adjacent_v62 = bool(getattr(kwargs['config'], 'sampling_adjacent_v62', False))
        self.leg_progress_v61 = bool(getattr(kwargs['config'], 'leg_progress_v61', False))
        # Diagnostic-only sampling control. Training checkpoints keep the
        # conservative 2cm future-root guard unless a renderer opts in.
        self.contact_root_guard_relaxed = bool(getattr(
            kwargs['config'], 'contact_root_guard_relaxed', False))
        self.contact_root_guard_limit_m = float(getattr(
            kwargs['config'], 'contact_root_guard_limit_m', .06))
        if self.volume_collision_v53 and not self.lower_body_collision_v52:
            raise ValueError('V53 body volumes require V52 lower-body surface coverage')
        if (self.feasible_training_v49 or self.feasible_guidance_v49) and not self.repair_v49_enabled:
            raise ValueError('V49 feasibility repair requires the V49 base repair')
        if (self.drift_training_v49 or self.drift_guidance_v49) and not self.repair_v49_enabled:
            raise ValueError('V49 drift repair requires V49 base repair')
        if self.repair_v49_enabled and (self.shared_plan_v50_enabled or
                self.support_pose_training_v51 or self.sampling_support_pose_v51):
            raise ValueError('V49 repair must not combine V50/V51 designs')
        if (self.repair_v49_event_arc or self.repair_v49_condition_clock) and not self.repair_v49_enabled:
            raise ValueError('V49 child options require the V49 repair flag')

    def _decode_motion(self, *args, **kwargs):
        motion = super()._decode_motion(*args, **kwargs)
        data = getattr(self, '_v49_feedback_data', None)
        if self.repair_v49_enabled and data is not None:
            from mix.motion.repair import fix_feedback_identity
            motion = fix_feedback_identity(self, motion, data)
        return motion

    def _predict_velocity(self, x, data, t):
        if self.canonical_neutral_shape:
            from mix.motion.shape import predict_velocity
            if self.repair_v49_enabled:
                from mix.motion.repair import feedback_identity
                with feedback_identity(self, data):
                    velocity = predict_velocity(self, x, data, t)
            else:
                velocity = predict_velocity(self, x, data, t)
        else:
            velocity = super()._predict_velocity(x, data, t)
        if not self.feedback_v2_enabled:
            return velocity
        tau = t[:, None, None]
        endpoint = x - tau * velocity
        decoded = endpoint * self.global_std + self.global_mean
        condition = contact_targets(data)
        active = condition['contact_valid'].reshape(*x.shape[:2], 2)
        active = active * data['frame_valid'][..., None]
        with torch.no_grad():
            state = contact_geometry(self, decoded.detach(), condition)
            root_rotation = raw_rotations(decoded.detach())[:, :, 0]
            def local(v):
                return torch.einsum('btji,bthj->bthi', root_rotation, v)
            target = condition['contact_points'].reshape(*x.shape[:2], 2, 3)
            shoulder = state['native'][:, :, [16, 17]]
            features = torch.cat((local(target-state['point']).clamp(-1, 1),
                local(target-shoulder).clamp(-1, 1),
                local(state['normal']), active[..., None],
                t[:, None, None, None].expand(*active.shape, 1)), -1)
        angles = self.hand_feedback_v2(features).tanh().reshape(*active.shape, 3, 3)
        angles = angles * active[..., None, None] * math.radians(self.mix_v2['contact_feedback_deg'])
        angles = smooth_correction(angles, data['frame_valid'])
        rotations = raw_rotations(decoded)
        delta = axis_angle_to_matrix(angles).flatten(2, 3)
        corrected = rotations[:, :, list(ARM_JOINTS)] @ delta
        six = matrix_to_rotation_6d(corrected)
        # Exact identity at zero initialization; retain six-dimensional scale
        # rather than silently normalizing every parent output.
        difference = six - matrix_to_rotation_6d(rotations[:, :, list(ARM_JOINTS)])
        change = torch.zeros_like(decoded)
        for i, joint in enumerate(ARM_JOINTS):
            change[..., 6*joint:6*(joint+1)] = difference[:, :, i]
        endpoint = endpoint + change / self.global_std
        return (x-endpoint)/tau

    def sample(self, data, steps=None, seed=None, guidance=None, *, physics_refiner=None):
        from mix.motion.guidance import sample
        enabled = self.mix_v2['sampling_guidance'] if guidance is None else guidance
        support = None
        if enabled and self.sampling_support_guidance_v3:
            from mix.motion.support_guidance import SupportGuide
            if self.sampling_support_pose_v51:
                from mix.motion.support_pose import SupportPoseGuide
                support = SupportPoseGuide(self.motion_fps)
            elif self.sampling_stability_v4:
                if self.idle_support_stability_v42:
                    from mix.motion.idle_stability import IdleStabilityGuide
                    support = IdleStabilityGuide(self.motion_fps)
                else:
                    from mix.motion.stability import StabilityGuide
                    support = StabilityGuide(self.motion_fps)
            else:
                support = SupportGuide(self.motion_fps)
            if self.drift_guidance_v49:
                from mix.motion.drift import DriftGuide
                support = DriftGuide(self.motion_fps)
            if self.feasible_guidance_v49:
                from mix.motion.feasible import FeasibleGuide
                support = FeasibleGuide(self.motion_fps)
            if self.foot_clearance_v54:
                if self.sampling_adjacent_v62:
                    if self.sampling_object_avoidance:
                        raise ValueError('V62 landing guide requires object avoidance off')
                    from mix.motion.adjacent_landing import AdjacentLanding
                    support = AdjacentLanding(self.motion_fps)
                elif self.sampling_object_avoidance:
                    from mix.motion.foot_clearance import FootGuide
                    support = FootGuide(self.motion_fps)
                else:
                    from mix.motion.contact_gait_guide import ContactGaitGuide
                    support = ContactGaitGuide(self.motion_fps)
        return sample(self, data, steps or 50, 42 if seed is None else seed,
                      enabled, support_guide=support, physics_refiner=physics_refiner)
