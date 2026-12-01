import math

import torch

from torch.nn import functional as F

from mix.motion.stability import StabilityGuide, smooth

from mix.motion.support_guidance import segments

from utils.foot_geometry import raw_rotations

from mix.motion.objectives.raw_constraints import contact_targets, reduce_channels, robust

from mix.motion.gait.locomotion import world_points

from utils.rotation_conversions import (
    axis_angle_to_matrix, matrix_to_axis_angle, matrix_to_rotation_6d,
    rotation_6d_to_matrix,
)

VERSION = 'mix_idle_support_stability_v42'

EXTRA = ('v42_idle_pelvis_loss', 'v42_idle_yaw_loss',
         'v42_idle_foot_orientation_loss', 'v42_idle_torso_loss')

SETTINGS = dict(contact_margin_frames=6, minimum_idle_frames=7,
                transition_frames=3, root_speed_mps=.15,
                root_correction_limit_deg=4., temporal_lags=(1, 4, 8),
                inference_gate_root_trend_frames=15)

@torch.no_grad()
def idle_weights(data, world, stance, fps=15.):
    """Separate actors, no hands, double support, slow root, tapered transitions.

    GT decides the mask in training, not the generated errors being penalized.
    Inference freezes it once; optimizing a candidate cannot escape the mask.
    """
    valid = data['frame_valid']
    active = contact_targets(data)['contact_valid'].reshape(*valid.shape, 2)
    active = (active.amax(-1) > .5).to(valid) * valid
    margin = SETTINGS['contact_margin_frames']
    near_contact = F.max_pool1d(active[:, None], 2*margin+1, 1, margin)[:, 0] > 0
    root = world[:, :, 0][..., [0, 2]]
    speed = torch.diff(root, dim=1).norm(dim=-1) * fps
    speed = torch.cat((speed[:, :1], speed), 1) if root.shape[1] > 1 else torch.zeros_like(valid)
    speed = smooth(speed[..., None], width=5, valid=valid)[..., 0]
    eligible = (valid > .5) & ~near_contact & (stance.amin(-1) > .5)
    eligible &= speed <= SETTINGS['root_speed_mps']
    weights = torch.zeros_like(valid)
    for actor in range(len(valid)):
        for start, end in segments(eligible[actor].cpu().numpy()):
            if end-start < SETTINGS['minimum_idle_frames']:
                continue
            clock = torch.arange(end-start, device=valid.device, dtype=valid.dtype)
            # Zero at both boundaries, smooth onset; gaps never get bridged.
            ramp = torch.minimum(clock, (end-start-1)-clock)
            u = (ramp / SETTINGS['transition_frames']).clamp(0, 1)
            weights[actor, start:end] = u.square() * (3-2*u)
    return weights

@torch.no_grad()
def inference_idle_weights(data, world, stance, fps=15.):
    # An early Flow endpoint can wobble fast while making no net progress.
    # Classify locomotion from its low-frequency trend, rather than exempting
    # the very oscillation this objective is meant to constrain. This filtered
    # copy is used ONLY to classify frames; generated motion is never filtered.
    trend = world.clone()
    trend[:, :, 0] = smooth(world[:, :, 0], width=SETTINGS['inference_gate_root_trend_frames'],
                            valid=data['frame_valid'])
    return idle_weights(data, trend, stance, fps)

def orientations(motion, data):
    rotation = raw_rotations(motion)
    root = data['motion_frame'][..., :3, :3] @ rotation[:, :, 0]
    feet = []
    for chain in ((1, 4, 7, 10), (2, 5, 8, 11)):
        foot = root
        for joint in chain:
            foot = foot @ rotation[:, :, joint]
            if joint in (7, 8, 10, 11):
                # Heel/ankle and toe articulation both matter. Holding only
                # toe orientation would let the ankle counter-rotate below it.
                feet.append(foot)
    return root, torch.stack(feet, 2)

def heading(rotation):
    # Anatomical lateral axis avoids the near-vertical-forward instability.
    right = rotation[..., :, 0][..., [0, 2]]
    return F.normalize(right, dim=-1, eps=1e-6)

def motion_residual(value, teacher, weights, scale):
    """GT-relative changes at multiple horizons, including slow sway cycles."""
    costs = []
    for lag in SETTINGS['temporal_lags']:
        if value.shape[1] <= lag:
            continue
        # Every intervening frame must remain in the same idle support run.
        mask = torch.stack([weights[:, i:weights.shape[1]-lag+i]
                            for i in range(lag+1)]).amin(0)
        residual = (value[:, lag:]-value[:, :-lag]) - (teacher[:, lag:]-teacher[:, :-lag])
        costs.append(reduce_channels(robust(residual/scale), mask))
    return torch.stack(costs).mean() if costs else value.sum()*0

def training_losses(model, motion, state, data):
    with torch.no_grad():
        truth = world_points(data['native_joints'], data)
        weights = idle_weights(data, truth, data['v2_teacher_stance'], model.motion_fps)
        gtroot, gtfeet = orientations(model._encode_motion(data), data)
        gttorso = F.normalize(truth[:, :, 12]-truth[:, :, 0], dim=-1, eps=1e-6)
    root, feet = orientations(motion, data)
    torso = F.normalize(state['world'][:, :, 12]-state['world'][:, :, 0], dim=-1, eps=1e-6)
    pelvis = 3*motion_residual(root[..., :, 1], gtroot[..., :, 1], weights, .05)
    yaw = 3*motion_residual(heading(root), heading(gtroot), weights, .05)
    foot = 3*motion_residual(feet.flatten(2), gtfeet.flatten(2), weights, .05)
    body = 2*motion_residual(torso, gttorso, weights, .05)
    return dict(zip(EXTRA, (pelvis, yaw, foot, body)))

@torch.no_grad()
def segment_reference(value, weights, constant=False):
    """One fixed reference per idle run, never a sliding self-sway teacher.

    Root/body retain a continuous net task change by interpolating endpoint
    neighborhoods. A planted foot has a constant orientation reference.
    """
    result = value.clone()
    for actor in range(len(weights)):
        for start, end in segments((weights[actor] > 0).cpu().numpy()):
            clip = value[actor, start:end]
            if constant:
                result[actor, start:end] = clip.median(dim=0).values
            else:
                count = min(3, len(clip))
                first, last = clip[:count].mean(0), clip[-count:].mean(0)
                u = torch.linspace(0, 1, len(clip), device=value.device, dtype=value.dtype)
                u = u.reshape(-1, *([1]*(value.ndim-2)))
                result[actor, start:end] = first[None]*(1-u)+last[None]*u
    return result

class IdleStabilityGuide(StabilityGuide):
    # Append only root. Ankle/foot joints already exist in GUIDED_JOINTS and
    # keep their original swing/ground/contact guidance outside idle support.
    torso_joints = (3, 6, 9, 0)

    @torch.no_grad()
    def initialize(self, model, reference, data):
        if self.initialized:
            return
        super().initialize(model, reference, data)
        from mix.motion.contact_support import geometry
        state = geometry(model, reference, data)
        view = dict(data, frame_valid=self.stability_valid)
        self.idle_weights = inference_idle_weights(view, state['world'], self.stance.to(self.stability_valid), self.fps)
        root, feet = orientations(reference, data)
        self.idle_up = F.normalize(segment_reference(root[..., :, 1], self.idle_weights), dim=-1, eps=1e-6)
        self.idle_heading = F.normalize(segment_reference(heading(root), self.idle_weights), dim=-1, eps=1e-6)
        foot_six = matrix_to_rotation_6d(feet)
        self.idle_feet = rotation_6d_to_matrix(
            segment_reference(foot_six, self.idle_weights, constant=True)).reshape_as(feet)
        torso = F.normalize(state['world'][:, :, 12]-state['world'][:, :, 0], dim=-1, eps=1e-6)
        self.idle_torso = F.normalize(segment_reference(torso, self.idle_weights), dim=-1, eps=1e-6)
        self.prepare_endpoint(reference)

    @torch.no_grad()
    def prepare_endpoint(self, reference):
        self.idle_current_root = raw_rotations(reference)[:, :, 0].detach()

    def smooth_torso_correction(self, angles, valid, joints):
        result = super().smooth_torso_correction(angles, valid, joints)
        index = joints.index(0)
        correction = smooth(angles[:, :, index], width=9, valid=valid)*self.idle_weights[..., None]
        # Bound the actual smoothed candidate inside every objective evaluation,
        # not just the unsmoothed optimizer variables (whose averages can drift).
        base = self.stability_rotations[:, :, 0]
        proposed = self.idle_current_root @ axis_angle_to_matrix(correction)
        offset = matrix_to_axis_angle(base.transpose(-1, -2) @ proposed)
        limit = math.radians(SETTINGS['root_correction_limit_deg'])
        bounded = offset*(limit/offset.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1)
        local = self.idle_current_root.transpose(-1, -2) @ base @ axis_angle_to_matrix(bounded)
        result[:, :, index] = matrix_to_axis_angle(local)*(self.idle_weights > 0)[..., None]
        return result

    @torch.no_grad()
    def bound_torso(self, reference, angles, joints):
        super().bound_torso(reference, angles, joints)
        index = joints.index(0)
        current = raw_rotations(reference)[:, :, 0]
        base = self.stability_rotations[:, :, 0]
        proposed = current @ axis_angle_to_matrix(angles[:, :, index])
        offset = matrix_to_axis_angle(base.transpose(-1, -2) @ proposed)
        limit = math.radians(SETTINGS['root_correction_limit_deg'])
        offset *= (limit/offset.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1)
        correction = current.transpose(-1, -2) @ base @ axis_angle_to_matrix(offset)
        angles[:, :, index] = matrix_to_axis_angle(correction)*(self.idle_weights > 0)[..., None]

    def stability_loss(self, model, candidate, state, valid):
        base = super().stability_loss(model, candidate, state, valid)
        root, feet = orientations(candidate, self.data)
        torso = F.normalize(state['world'][:, :, 12]-state['world'][:, :, 0], dim=-1, eps=1e-6)
        pelvis = reduce_channels(robust((root[..., :, 1]-self.idle_up)/.06), self.idle_weights)
        yaw = reduce_channels(robust((heading(root)-self.idle_heading)/.06), self.idle_weights)
        foot = reduce_channels(robust((feet-self.idle_feet).flatten(2)/.06), self.idle_weights)
        body = reduce_channels(robust((torso-self.idle_torso)/.06), self.idle_weights)
        return base+6*pelvis+4*yaw+5*foot+4*body

    def metadata(self):
        result = super().metadata()
        result.update(stability_version=VERSION, idle_support_guidance=True,
                      root_rotation_guidance='tapered_no_contact_double_support_only',
                      idle_weighted_frames_per_actor=self.idle_weights.sum(1).tolist(),
                      idle_settings=SETTINGS, foot_orientation_space='world',
                      foot_orientation_joints=[7, 10, 8, 11],
                      idle_gate_speed_source='first endpoint root trend; classification only, no motion smoothing',
                      root_cumulative_rotation_limit_deg=SETTINGS['root_correction_limit_deg'])
        return result
