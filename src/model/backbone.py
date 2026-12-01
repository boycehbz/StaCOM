"""Flow Matching motion model for corrected SMPL-X interaction data.

The representation is 223-D: SMPL-X body pose 6D (132; root plus 21 body
joints), shape (10), object-relative root translation (3), and SMPL-X Halpe
joint xyz (26*3). Contact conditions remain framewise and are never collapsed
into a sequence-level token.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from mix.paths import SOURCE_ROOT
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from model.blocks import TransformerBlock, PositionalEncoding, FinalLayer, zero_module
from mix.motion.objectives.grounding import ground_plane, vertex_heights, foot_heights, masked_mean
from mix.motion.objectives.constraints import MotionConstraints
from mix.motion.objectives.object_penetration import ObjectPenetration
from mix.motion.objectives.transitions import MotionTransitions
from mix.motion.objectives.posture import MotionPosture
from utils.rotation_conversions import (
    axis_angle_to_matrix,
    matrix_to_axis_angle,
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        half_dim = self.dim // 2
        scale = math.log(10000) / max(half_dim - 1, 1)
        emb = torch.exp(torch.arange(half_dim, device=x.device) * -scale)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class NewMotionModel(MotionPosture, MotionTransitions, ObjectPenetration, MotionConstraints, nn.Module):
    """Conditional Flow Matching model with object-relative SMPL-X motion."""

    pose_axis_dim = 22 * 3
    pose_dim = 22 * 6
    shape_dim = 10
    trans_dim = 3
    joint_dim = 26 * 3
    param_dim = pose_dim + shape_dim + trans_dim
    input_feats = pose_dim + shape_dim + trans_dim + joint_dim

    def __init__(self, smpl_model, num_joints=26, frame_length=120,
                 use_palm_joints=True, config=None):
        super().__init__()
        self.hands_enabled = bool(getattr(config, 'hands_enabled', False))
        self.reuse_motion_decodes = bool(getattr(config, 'reuse_motion_decodes', True))
        if self.hands_enabled:
            self.pose_axis_dim = 156
            self.pose_dim = 312
            num_joints = 66
            self.joint_dim = num_joints * 3
            self.param_dim = self.pose_dim + self.shape_dim + self.trans_dim
            self.input_feats = self.param_dim + self.joint_dim
        self.round6_enabled = bool(getattr(config, "round6_enabled", False))
        self.round6_revised_enabled = bool(getattr(config, "round6_revised_enabled", False))
        self.round9_enabled = bool(getattr(config, "round9_enabled", False))
        self.walk_revised_enabled = bool(getattr(config, "walk_revised_enabled", False))
        self.step_gt_enabled = bool(getattr(config, "step_gt_enabled", False))
        self.step_gt_settings = dict(getattr(config, "step_gt_settings", {}))
        self.foot_landing_repair_enabled = bool(getattr(config, "foot_landing_repair_enabled", False))
        self.foot_landing_repair_settings = dict(getattr(config, "foot_landing_repair_settings", {}))
        self.gait_head_repair_enabled = bool(getattr(config, "gait_head_repair_enabled", False))
        self.gait_head_repair_settings = dict(getattr(config, "gait_head_repair_settings", {}))
        self.smpl = smpl_model
        from mix.motion.gait.locomotion import init_locomotion
        init_locomotion(self, config)
        if self.locomotion_enabled and not self.hands_enabled:
            raise ValueError('Locomotion supervision requires the round4 hand decoder')
        self.init_constraints(config)
        self.ground_enabled = bool(getattr(config, "ground_enabled", True))
        self.ground_height = float(getattr(config, "ground_height", 0.0))
        self.ground_penetration_weight = float(getattr(config, "ground_penetration_weight", 80.0))
        self.ground_floating_weight = float(getattr(config, "ground_floating_weight", 80.0))
        self.ground_floating_tolerance_m = float(getattr(config, "ground_floating_tolerance_m", 0.01))
        if min(self.ground_penetration_weight, self.ground_floating_weight, self.ground_floating_tolerance_m) < 0:
            raise ValueError("Ground loss weights and floating tolerance must be nonnegative")
        self.sampling_ground_projection = bool(getattr(config, "sampling_ground_projection", True))
        self.last_grounding_metrics = {}
        # These defaults are not motion outputs. Keep the decoder identical to
        # the fresh dataset/render decoder, while retaining gradients to inputs.
        self.smpl.requires_grad_(False)
        self.init_object_penetration(config)
        if self.ground_enabled:
            with torch.no_grad():
                for parameter in self.smpl.parameters():
                    parameter.zero_()
            # Native SMPL-X ankle/foot indices, NOT SMPL24 or Halpe26 indices.
            dominant_joint = self.smpl.model.lbs_weights.argmax(-1)
            for name, ids in (("left_foot_vertices", (7, 10)), ("right_foot_vertices", (8, 11))):
                indices = ((dominant_joint == ids[0]) | (dominant_joint == ids[1])).nonzero().flatten()
                if indices.numel() == 0:
                    raise ValueError("SMPL-X decoder has no foot vertices")
                self.register_buffer(name, indices, persistent=False)
        self.num_frames = frame_length
        self.num_joints = num_joints
        self.num_timesteps = 100
        self.sigma_min = 0.001
        self.sampling_num_steps = int(getattr(config, "sampling_num_steps", 50)) if config else 50
        self.integration_strength = float(getattr(config, "integration_strength", 1.0)) if config else 1.0
        self.sampling_use_contact_guidance = bool(getattr(config, "sampling_use_contact_guidance", True)) if config else True
        self.sampling_use_temporal_guidance = bool(getattr(config, "sampling_use_temporal_guidance", True)) if config else True
        self.sampling_contact_guidance_weight = float(getattr(config, "sampling_contact_guidance_weight", 100.0)) if config else 100.0
        self.sampling_contact_trans_guidance_scale = float(getattr(config, "sampling_contact_trans_guidance_scale", 0.7)) if config else 0.7
        self.sampling_temporal_guidance_weight = float(getattr(config, "sampling_temporal_guidance_weight", 400.0)) if config else 400.0

        stats_dir = Path(getattr(config, "motion_stats_dir", "data")) if config else Path("data")
        mean_path = Path(getattr(config, "motion_mean_path", stats_dir / "new_motion_mean_223.npy")) if config else stats_dir / "new_motion_mean_223.npy"
        std_path = Path(getattr(config, "motion_std_path", stats_dir / "new_motion_std_223.npy")) if config else stats_dir / "new_motion_std_223.npy"
        checkpoint_buffers = getattr(config, 'checkpoint_buffers', None)
        if checkpoint_buffers is None:
            mean = torch.from_numpy(np.load(mean_path)).float()
            std = torch.from_numpy(np.load(std_path)).float().clamp_min(1e-4)
        else:
            mean = checkpoint_buffers['global_mean']
            std = checkpoint_buffers['global_std']
        if mean.shape != (self.input_feats,) or std.shape != (self.input_feats,):
            raise ValueError(f"Expected statistics shape {(self.input_feats,)}, got {mean.shape}/{std.shape}")
        self.register_buffer("global_mean", mean)
        self.register_buffer("global_std", std)

        self.max_agents = 1
        self.num_hand_tokens = 2
        self.feature_emb_dim = 256
        self.bps_feature_dim = 1024
        self.object_pose_feature_dim = 12
        self.contact_point_dim = 6
        self.contact_valid_dim = 2
        self.contact_condition_dim = 8  # 6 point coordinates + 2 framewise valid flags
        self.contact_normal_dim = 6
        self.object_condition_dim = (
            self.object_pose_feature_dim
            + self.bps_feature_dim
            + self.contact_point_dim
            + self.contact_normal_dim
            + self.contact_valid_dim
        )
        self.latent_dim = 512
        self.ff_size = self.latent_dim * 2
        self.num_layers = 8
        self.num_heads = 8
        self.dropout = 0.1

        if use_palm_joints:
            self.palm_joint_indices = tuple(getattr(config, "palm_joint_indices", (28, 43))) if config else (28, 43)
        else:
            self.palm_joint_indices = (9, 10)
        if len(self.palm_joint_indices) != 2:
            raise ValueError("palm_joint_indices must contain two native SMPL-X joint indices")
        print(f"[Model] Using contact joints: {self.palm_joint_indices}")

        self.contact_loss_weight = float(getattr(config, "contact_loss_weight", 160.0)) if config else 160.0
        self.penetration_loss_weight = float(getattr(config, "penetration_loss_weight", 20.0)) if config else 20.0
        self.root_vel_smooth_weight = float(getattr(config, "root_vel_smooth_weight", 0.0)) if config else 0.0
        self.pose_temporal_smooth_weight = float(getattr(config, "pose_temporal_smooth_weight", 0.5)) if config else 0.5
        self.flow_loss_weight = float(getattr(config, "flow_loss_weight", 1.0)) if config else 1.0
        self.l1_loss_weight = float(getattr(config, "l1_loss_weight", 40.0)) if config else 40.0
        self.joint_loss_weight = float(getattr(config, "joint_loss_weight", 20.0)) if config else 20.0
        self.joint_consistency_weight = float(getattr(config, "joint_consistency_weight", 10.0)) if config else 10.0

        self.sequence_pos_encoder = PositionalEncoding(self.latent_dim, dropout=0)
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(256), nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 512)
        )
        self.motion_embed = nn.Linear(self.input_feats + 1, self.latent_dim)
        self.cond_fusion = nn.Linear(self.feature_emb_dim * 3, self.feature_emb_dim)
        self.feature_embed = nn.Linear(self.feature_emb_dim, self.latent_dim)
        self.object_feature_proj = nn.Sequential(
            nn.LayerNorm(self.object_condition_dim),
            nn.Linear(self.object_condition_dim, self.latent_dim),
            nn.GELU(),
            nn.Linear(self.latent_dim, self.latent_dim),
        )
        self.blocks = nn.ModuleList([
            TransformerBlock(num_heads=self.num_heads, latent_dim=self.latent_dim,
                             dropout=self.dropout, ff_size=self.ff_size)
            for _ in range(self.num_layers)
        ])
        self.out = zero_module(FinalLayer(self.latent_dim, self.input_feats))
        self.project = nn.Sequential(nn.LayerNorm(12), nn.Linear(12, 256))
        self.bps_project = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 256))
        self.contact_project = nn.Sequential(nn.LayerNorm(8), nn.Linear(8, 256))
        self.init_transitions(config)
        self.init_posture(config)
        if self.hands_enabled:
            from utils.body import init_hand_training
            init_hand_training(self, config)
        if self.round6_enabled:
            from mix.motion.gait.interaction_losses import init_round6
            init_round6(self,config)
        if self.round6_revised_enabled:
            from mix.motion.gait.palm_supervision import init_revised
            init_revised(self, config)
        from mix.motion.gait.interaction_safety import init as init_interaction_safety
        init_interaction_safety(self,config)
        if self.ground_enabled:
            # No LayerNorm on four plane values: absolute distance is essential.
            self.ground_project = nn.Sequential(nn.Linear(4, 128), nn.SiLU(), nn.Linear(128, self.latent_dim))
        # Single-person inference never executes the partner cross-attention.
        # Object cross-attention remains trainable.
        for block in self.blocks:
            block.ca_block.requires_grad_(False)
        from mix.motion.gait.learned_gait import init as init_learned_gait
        init_learned_gait(self,config)

    def _apply(self, fn, recurse=True):
        result=super()._apply(fn,recurse=recurse)
        if getattr(self,'round6_enabled',False):
            # Derive FK constants on their final device both initially and
            # after restoration, avoiding CPU/GPU GEMM rounding differences.
            self.smpl.joint_decoder.refresh(self.smpl.model)
        return result

    def load_state_dict(self, state_dict, strict=True):
        if self.ground_enabled:
            for name, parameter in self.smpl.named_parameters():
                value = state_dict.get("smpl." + name)
                if value is not None and torch.count_nonzero(value).item():
                    raise ValueError("Checkpoint contains trained SMPL-X defaults; start a fresh ground-aware run. "
                                     "Legacy reproduction requires ground_enabled=False.")
        return super().load_state_dict(state_dict, strict=strict)

    def _extract_contact_condition(self, data):
        points_shape = data["contact_points"].shape
        valid_shape = data["contact_valid"].shape
        if len(points_shape) != 5 or tuple(points_shape[-3:]) != (1, 2, 3):
            raise ValueError(
                "contact_points must be framewise with shape (B,T,1,2,3), "
                f"got {tuple(points_shape)}"
            )
        if len(valid_shape) != 4 or tuple(valid_shape[-2:]) != (1, 2):
            raise ValueError(
                "contact_valid must be framewise with shape (B,T,1,2), "
                f"got {tuple(valid_shape)}"
            )
        points = data["contact_points"].reshape(data["contact_points"].shape[0], data["contact_points"].shape[1], 6)
        valid = data["contact_valid"].reshape(data["contact_valid"].shape[0], data["contact_valid"].shape[1], 2)
        if self.transitions_enabled:
            valid = (valid > .5).to(points) * data.get('frame_valid',torch.ones_like(valid[...,0]))[...,None]
            points = torch.where(valid.repeat_interleave(3,-1) > .5, points, 0.)
        return torch.cat([points, valid], dim=-1)

    def _build_object_condition(self, data):
        obj_pose = data["obj_pose"]
        # Remove the arbitrary world translation from the condition.
        obj_translation = obj_pose[..., :3, 3]
        if self.round6_enabled:
            # Only horizontal origin is arbitrary; absolute object height
            # relative to the floor remains necessary interaction information.
            obj_translation = obj_translation - data['motion_frame'][...,:3,3]
        else:
            obj_translation = obj_translation - obj_translation[:, :1]
        rotation = obj_pose[..., :3, :3].reshape(*obj_pose.shape[:2], 9)
        pose_feat = torch.cat([rotation, obj_translation], dim=-1)
        contact = self._extract_contact_condition(data)
        contact_normals = data.get("contact_normals")
        if contact_normals is None:
            contact_normals = torch.zeros_like(data["contact_points"])
        if tuple(contact_normals.shape[-3:]) != (1, 2, 3):
            raise ValueError(
                "contact_normals must be framewise with shape (B,T,1,2,3), "
                f"got {tuple(contact_normals.shape)}"
            )
        normals = contact_normals.reshape(
            contact_normals.shape[0], contact_normals.shape[1], self.contact_normal_dim
        )
        points = contact[..., :self.contact_point_dim]
        valid = contact[..., self.contact_point_dim:]
        if self.transitions_enabled:
            normals = torch.where(valid.repeat_interleave(3,-1) > .5,normals,0.)
        pose_emb = self.project(pose_feat)
        bps_emb = self.bps_project(data["obj_bps"])
        contact_emb = self.contact_project(contact)
        fused = self.cond_fusion(torch.cat([pose_emb, bps_emb, contact_emb], dim=-1))
        condition = self.feature_embed(fused)
        object_raw = torch.cat([pose_feat, data["obj_bps"], points, normals, valid], dim=-1)
        object_features = self.object_feature_proj(object_raw)
        if self.ground_enabled:
            ground_features = self.ground_project(ground_plane(data, self.ground_height))
            condition = condition + ground_features
            object_features = object_features + ground_features
        if self.transitions_enabled:
            condition,object_features=self.transition_condition(condition,object_features,data)
        return self.posture_condition(condition, object_features, data)

    def _encode_motion(self, data):
        pose = data["pose"].squeeze(2)
        shape = data["betas"].squeeze(2)
        trans = data["trans"].squeeze(2)
        B, T = pose.shape[:2]
        pose6d = matrix_to_rotation_6d(
            axis_angle_to_matrix(pose.reshape(-1, 3))
        ).reshape(B, T, self.pose_dim)
        if "joints" in data:
            joints = data["joints"].reshape(B, T, self.num_joints, 3).to(pose.dtype)
        else:
            with torch.no_grad():
                _, joints = self.smpl(
                    shape.reshape(-1, self.shape_dim),
                    pose.reshape(-1, self.pose_axis_dim),
                    trans.reshape(-1, self.trans_dim),
                    halpe=True,
                )
            joints = joints.reshape(B, T, self.num_joints, 3)
        joints = joints.reshape(B, T, self.joint_dim)
        return torch.cat([pose6d, shape, trans, joints], dim=-1)

    def _decode_motion(self, x_norm, static_shape=True, frame_valid=None):
        x = x_norm * self.global_std + self.global_mean
        if static_shape:
            shape_values = x[..., self.pose_dim:self.pose_dim + self.shape_dim]
            if frame_valid is None:
                shape = shape_values.mean(dim=1, keepdim=True)
            else:
                mask = frame_valid.to(dtype=x.dtype).reshape(x.shape[0], x.shape[1], 1)
                shape = (shape_values * mask).sum(dim=1, keepdim=True) / mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            x = x.clone()
            x[..., self.pose_dim:self.pose_dim + self.shape_dim] = shape.expand(-1, x.shape[1], -1)
        return x

    def _decode_smpl(self, x, return_native=False):
        B, T = x.shape[:2]
        pose6d = x[..., :self.pose_dim].reshape(-1, 6)
        pose = matrix_to_axis_angle(rotation_6d_to_matrix(pose6d)).reshape(-1, self.pose_axis_dim)
        shape = x[..., self.pose_dim:self.pose_dim + self.shape_dim].reshape(-1, self.shape_dim)
        trans = x[..., self.pose_dim + self.shape_dim:self.pose_dim + self.shape_dim + self.trans_dim].reshape(-1, self.trans_dim)
        if return_native:
            if not self.hands_enabled:
                raise ValueError('Native mesh reuse requires the round4 decoder')
            output = self.smpl.output(shape, pose, trans)
            return (output.vertices.reshape(B,T,-1,3),
                    self.smpl.auxiliary_joints(output).reshape(B,T,self.num_joints,3),
                    output.joints.reshape(B,T,-1,3))
        verts, joints = self.smpl(shape, pose, trans, halpe=True)
        return verts.reshape(B, T, -1, 3), joints.reshape(B, T, self.num_joints, 3)

    def _contact_loss(self, x, data, t=None):
        if self.round6_revised_enabled:
            from mix.motion.gait.palm_supervision import contact_loss
            return contact_loss(self, x, data, t)
        if self.constraints_enabled:
            return self.robust_contact_loss(x, data, t)
        valid = data["contact_valid"].squeeze(2) > 0.5
        if not valid.any():
            return x.new_zeros(())
        B, T = x.shape[:2]
        pose6d = x[..., :self.pose_dim].reshape(-1, 6)
        pose = matrix_to_axis_angle(rotation_6d_to_matrix(pose6d)).reshape(-1, self.pose_axis_dim)
        shape = x[..., self.pose_dim:self.pose_dim + self.shape_dim].reshape(-1, self.shape_dim)
        trans = x[..., self.pose_dim + self.shape_dim:self.pose_dim + self.shape_dim + self.trans_dim].reshape(-1, self.trans_dim)
        # Contact cache was built from native SMPL-X joints 28/43, not Halpe joints.
        native_joints = self.smpl(shape, pose, trans, joints_only=True)
        palms = native_joints[:, list(self.palm_joint_indices), :].reshape(B, T, 2, 3)
        target = data["contact_points"].squeeze(2)
        dist2 = ((palms - target) ** 2).sum(dim=-1)
        mask = valid.float() * data.get("frame_valid", torch.ones_like(valid[..., 0])).unsqueeze(-1)
        return (dist2 * mask).sum() / mask.sum().clamp_min(1.0)

    def _ground_penetration_loss(self, verts, data, t=None):
        if not self.ground_enabled:
            return verts.sum() * 0.
        plane = ground_plane(data, self.ground_height)
        heights = vertex_heights(verts, plane)
        mask = data.get("frame_valid", torch.ones_like(heights[..., 0])).to(verts)
        # Worst penetrating vertex avoids dilution over ~10k mesh vertices.
        # No support-foot target or ordering of feet versus other body parts.
        values = torch.relu(-heights.amin(-1)).square()
        penetration = masked_mean(values, mask) if t is None else self.time_reduce(values, mask, t)
        return penetration * self.ground_penetration_weight

    def _ground_floating_loss(self, verts, data, t=None):
        """Penalize both feet being airborne; a raised swing foot is allowed.

        Use actual mesh feet and the world floor, not auxiliary joints or an
        ordering between feet and other body parts. No GT support selector.
        This standing-task prior also penalizes intentional two-foot jumps.
        """
        if not self.ground_enabled:
            return verts.sum() * 0.
        heights = vertex_heights(verts, ground_plane(data, self.ground_height))
        feet = foot_heights(heights, self.left_foot_vertices, self.right_foot_vertices)
        mask = data.get("frame_valid", torch.ones_like(feet[..., 0])).to(verts)
        if getattr(self,'v3_plan_authority_enabled',False):
            # The plan owns support. If both feet are accidentally airborne,
            # lowering the lower SWING foot would contradict its lift target.
            support=self.last_gait_plan['state'][...,0].detach().to(feet)
            error=torch.relu(feet-self.ground_floating_tolerance_m).square()
            values=(error*support).sum(-1)/support.sum(-1).clamp_min(1.)
        elif self.training and getattr(self,'toe_heel_objective_version',None)=='root_step_v5' and not getattr(self,'learned_gait_enabled',False):
            from mix.motion.gait.root_step_lift import support_mask
            support=support_mask(self,data).to(feet)
            # Avoid selecting the lower swing foot and pulling it down during
            # its rise. Ground ONLY expected support feet in the training path.
            error=torch.relu(feet-self.ground_floating_tolerance_m).square()
            values=(error*support).sum(-1)/support.sum(-1).clamp_min(1.)
        else:
            values = torch.relu(feet.amin(-1) - self.ground_floating_tolerance_m).square()
        floating = masked_mean(values, mask) if t is None else self.time_reduce(values, mask, t)
        return floating * self.ground_floating_weight

    @torch.no_grad()
    def ground_metrics(self, verts, data):
        heights = vertex_heights(verts, ground_plane(data, self.ground_height))
        feet = foot_heights(heights, self.left_foot_vertices, self.right_foot_vertices)
        mask = data.get("frame_valid", torch.ones_like(feet[..., 0])).to(verts)
        return {
            "floor_penetration_m": masked_mean(torch.relu(-heights.amin(-1)), mask),
            "floating_height_m": masked_mean(torch.relu(feet.amin(-1)), mask),
            "floating_height_max_m": (torch.relu(feet.amin(-1)) * mask).amax(),
            "floor_penetration_max_m": (torch.relu(-heights.amin(-1)) * mask).amax(),
            "support_gap_m": masked_mean(feet.amin(-1).abs(), mask),
            "support_gap_max_m": (feet.amin(-1).abs() * mask).amax(),
            "unsupported_frame_rate": masked_mean((feet.amin(-1).abs() > 0.01).to(verts), mask),
        }

    @torch.no_grad()
    def _project_to_ground(self, x, data):
        """Final vertical mesh projection, after ALL ODE/CMA steps.

        Does not change world XZ, rotations, shape, or force both feet down.
        If a non-foot body part is lower, floor safety takes precedence and
        unsupported frames are reported, rather than hidden as successful.
        """
        verts, _ = self._decode_smpl(x)
        plane = ground_plane(data, self.ground_height)
        heights = vertex_heights(verts, plane)
        feet = foot_heights(heights, self.left_foot_vertices, self.right_foot_vertices)
        mask = data.get("frame_valid", torch.ones_like(feet[..., 0])).to(x)
        dy = torch.maximum(-feet.amin(-1), -heights.amin(-1)) * mask
        self.last_grounding_metrics = {"raw_" + k: float(v) for k, v in self.ground_metrics(verts, data).items()}
        projected = x.clone()
        start = self.pose_dim + self.shape_dim
        projected[..., start:self.param_dim] += dy[..., None] * plane[..., :3]
        final_verts, final_joints = self._decode_smpl(projected)
        # Auxiliary coordinates must track the corrected mesh, not stale x.
        projected[..., self.param_dim:] = torch.where(
            mask[..., None] > 0.5, final_joints.flatten(-2), x[..., self.param_dim:])
        self.last_grounding_metrics.update({"final_" + k: float(v) for k, v in self.ground_metrics(final_verts, data).items()})
        self.last_grounding_metrics["vertical_correction_mean_m"] = float(masked_mean(dy.abs(), mask))
        self.last_grounding_metrics["vertical_correction_max_m"] = float(dy.abs().max())
        return projected

    def _root_smooth_loss(self, x, data):
        frame_valid = data.get("frame_valid")
        if frame_valid is None or x.shape[1] < 3:
            return x.new_zeros(())
        trans = x[..., self.pose_dim + self.shape_dim:self.pose_dim + self.shape_dim + self.trans_dim]
        acc = trans[:, 2:] - 2 * trans[:, 1:-1] + trans[:, :-2]
        mask = frame_valid[:, 2:]
        return ((acc.square().sum(-1) * mask).sum() / mask.sum().clamp_min(1.0))

    def _pose_smooth_loss(self, x, data):
        frame_valid = data.get("frame_valid")
        if frame_valid is None or x.shape[1] < 2:
            return x.new_zeros(())
        pose = x[..., :self.pose_dim]
        diff = pose[:, 1:] - pose[:, :-1]
        if self.walk_revised_enabled:
            from mix.motion.gait.walk_revised import phase_mask
            diff = diff * phase_mask(x)[:self.pose_dim]
        mask = frame_valid[:, 1:]
        return ((diff.square().sum(-1) * mask).sum() / mask.sum().clamp_min(1.0))

    def _predict_velocity(self, x, data, t):
        if getattr(self,'walkpredict_v3_enabled',False):
            from mix.motion.gait.walkpredict import predict_velocity
            return predict_velocity(self,x,data,t)
        B, T = x.shape[:2]
        condition, obj_features = self._build_object_condition(data)
        gait_plan=None
        if getattr(self,'learned_gait_enabled',False):
            from mix.motion.gait.learned_gait import predict
            gait_plan=predict(self,condition+obj_features,data)
        t_frame = t.view(B, 1).expand(B, T)
        fused = self.sequence_pos_encoder(
            self.motion_embed(torch.cat([x, t_frame.unsqueeze(-1)], dim=-1)) + condition
        )
        t_emb = self.time_mlp(t * self.num_timesteps).unsqueeze(1).expand(-1, T, -1)
        for block in self.blocks:
            fused = block(fused, y=None, emb=t_emb, obj_features=obj_features, use_cross_attention=False)
        velocity=self.out(fused)
        if gait_plan is not None:
            from mix.motion.gait.learned_gait import add_velocity
            base_velocity=velocity
            velocity=add_velocity(self,base_velocity,fused,gait_plan)
            if getattr(self,'trajectory_step_enabled',False) and self.trajectory_step_settings.feedback:
                from mix.motion.gait.trajectory_step_plan import feedback
                provisional=self._decode_motion(
                    x.detach()-t[:,None,None]*velocity.detach()*self.integration_strength,
                    frame_valid=data.get('frame_valid'))
                observed=feedback(self,provisional,data,t)
                gait_plan=predict(self,condition+obj_features,data,observed)
                velocity=add_velocity(self,base_velocity,fused,gait_plan)
        return velocity * self.integration_strength

    def _temporal_sampling_loss(self, x, data):
        """Frame-to-frame pose/trans smoothness used during ODE sampling."""
        frame_valid = data.get("frame_valid")
        if frame_valid is None or x.shape[1] < 2:
            return x.new_zeros(())
        pose_diff = x[:, 1:, :self.pose_dim] - x[:, :-1, :self.pose_dim]
        if getattr(self, 'learned_gait_enabled', False):
            # A leg moving quickly in the air is not jitter.
            from mix.motion.gait.walk_revised import phase_mask
            pose_diff = pose_diff * phase_mask(x)[:self.pose_dim]
        trans_start = self.pose_dim + self.shape_dim
        trans_end = trans_start + self.trans_dim
        trans_diff = x[:, 1:, trans_start:trans_end] - x[:, :-1, trans_start:trans_end]
        mask = (frame_valid[:, 1:] * frame_valid[:, :-1]).to(x.dtype)
        denom = mask.sum().clamp_min(1.0)
        # Match the reference sampler: sum coordinate-wise squared changes,
        # then normalize only by valid frame pairs.
        result=((pose_diff.square().sum(-1) + trans_diff.square().sum(-1)) * mask).sum() / denom
        from mix.motion.refinement.leg_postprocess import enabled as leg_post_enabled
        if getattr(self,'learned_gait_forward_enabled',False) and leg_post_enabled(self):
            from mix.motion.gait.learned_gait_forward import sampling_loss
            result=result+sampling_loss(self,x,frame_valid.to(x))
        return result

    def _filter_contact_gradient(self, grad, data=None):
        """Keep contact corrections on the explicitly allowed motion fields.

        Contact guidance is intentionally conservative: the root rotation only
        uses its first two 6D channels, and root translation only uses the
        horizontal x/z axes.  This dataset is Y-up, so y is world height and
        must not be moved by a hand-contact correction.
        Torso and arm rotations remain available so the hand can reach the
        anchor without changing shape or the auxiliary-joint block directly.
        """
        if self.constraints_enabled:
            filtered = torch.zeros_like(grad)
            filtered[...,:self.pose_dim] = grad[...,:self.pose_dim]*self.contact_joint_scales.repeat_interleave(6)
            return filtered
        filtered = torch.zeros_like(grad)
        # Root pose: only the first two channels of the 6D representation.
        filtered[..., :2] = grad[..., :2]
        torso_joint_ids = (3, 6, 9, 12)
        # SMPL-X body pose has exactly 22 rotations indexed 0..21.  Do not
        # include legacy SMPL hand slots 22/23: their slices overlap betas and
        # translation in the 223-D layout.
        arm_joint_ids = (13, 14, 16, 17, 18, 19, 20, 21)
        for joint_id in torso_joint_ids + arm_joint_ids:
            start = joint_id * 6
            filtered[..., start:start + 6] = grad[..., start:start + 6]
        trans_start = self.pose_dim + self.shape_dim
        # Translation is represented in the moving object's local frame.  To
        # protect world height under object rotations, project the real-space
        # gradient into world coordinates, remove world-Y, then map it back.
        trans_grad = grad[..., trans_start:trans_start + self.trans_dim]
        std = self.global_std[trans_start:trans_start + self.trans_dim].to(grad)
        trans_grad_real = trans_grad * std
        if data is not None and "obj_pose" in data:
            rotation = data["obj_pose"][..., :3, :3].to(dtype=grad.dtype, device=grad.device)
            world_grad = torch.einsum("btij,btj->bti", rotation, trans_grad_real)
            world_grad = world_grad.clone()
            world_grad[..., 1] = 0.0
            trans_grad_real = torch.einsum("btji,bti->btj", rotation, world_grad)
        else:
            # Fallback for standalone callers with no object trajectory.
            trans_grad_real = trans_grad_real.clone()
            trans_grad_real[..., 1] = 0.0
        filtered[..., trans_start:trans_start + self.trans_dim] = (
            trans_grad_real / std.clamp_min(1e-6)
            * self.sampling_contact_trans_guidance_scale
        )
        return filtered

    def _guided_velocity(self, x, velocity, data, t, step, steps):
        if self.constraints_enabled:
            return self.constrained_guided_velocity(x, velocity, data, t, step, steps)
        has_contact = data.get("contact_valid") is not None and data["contact_valid"].bool().any()
        use_contact = self.sampling_use_contact_guidance and has_contact
        use_temporal = self.sampling_use_temporal_guidance and step < steps - 2
        if not use_contact and not use_temporal:
            return velocity
        with torch.enable_grad():
            x_grad = x.detach().requires_grad_(True)
            decoded = self._decode_motion(x_grad, frame_valid=data.get("frame_valid"))
            correction = torch.zeros_like(x_grad)
            if use_contact:
                contact_loss = self._contact_loss(decoded, data)
                grad_contact = torch.autograd.grad(
                    contact_loss, x_grad, retain_graph=use_temporal, allow_unused=False
                )[0]
                correction = correction + self.sampling_contact_guidance_weight * self._filter_contact_gradient(grad_contact, data)
            if use_temporal:
                smooth_loss = self._temporal_sampling_loss(x_grad, data)
                grad_smooth = torch.autograd.grad(smooth_loss, x_grad, allow_unused=False)[0]
                smooth_weight = self.sampling_temporal_guidance_weight * (step / max(steps, 1))
                correction = correction + smooth_weight * grad_smooth
        # Sampling integrates x <- x - dt * velocity, hence the correction
        # sign is opposite to the legacy forward-time sampler.
        from mix.motion.refinement.leg_postprocess import guidance
        return velocity + guidance(self, correction.detach())

    @torch.no_grad()
    def sample(self, data, steps=None, seed=None):
        steps = int(steps or self.sampling_num_steps)
        self.last_contact_metrics = {}
        if self.hands_enabled:
            self.last_hand_metrics = {}
        if self.round6_enabled and 'motion_frame' not in data:
            from utils.hand_geometry import convert_condition,convert_motion
            converted=convert_condition(data)
            # Legacy rendering API returns object-local motion; training and
            # internal sampling explicitly carry motion_frame and stay fixed-world.
            if 'collision_grid' not in converted:
                raise ValueError('Round6 inference requires cached object mesh geometry')
            result=self.sample(converted,steps=steps,seed=seed)
            return convert_motion(self,result,converted['motion_frame'],data['obj_pose'])
        device = data["obj_bps"].device
        B, T = data["obj_bps"].shape[:2]
        generator = torch.Generator(device=device)
        if seed is not None:
            generator.manual_seed(int(seed))
        x = torch.randn((B, T, self.input_feats), generator=generator, device=device, dtype=data["obj_bps"].dtype)
        dt = 1.0 / steps
        for step in range(steps):
            t_value = 1.0 - step * dt
            t = torch.full((B,), t_value, device=device, dtype=x.dtype)
            velocity = self._predict_velocity(x, data, t)
            velocity = self._guided_velocity(x, velocity, data, t, step, steps)
            x = x - dt * velocity
            # Physics is a black-box replacement, not a differentiable
            # gradient.  The caller supplies it for the penultimate step so
            # the final Flow step can settle the corrected state.
            if step == steps - 2:
                refiner = data.get("physics_refiner")
                if callable(refiner):
                    x = refiner(x).detach()
        decoded = self._decode_motion(x, frame_valid=data.get("frame_valid"))
        self.last_grounding_metrics = {}
        if self.round6_enabled:
            if self.round6_revised_enabled:
                from mix.motion.refinement.clearance_solver import closed_loop
            else:
                from mix.motion.gait.interaction_losses import closed_loop
            return closed_loop(self,decoded,data)
        if self.ground_enabled and self.sampling_ground_projection:
            decoded = self._project_to_ground(decoded, data)
        elif self.ground_enabled:
            verts, _ = self._decode_smpl(decoded)
            self.last_grounding_metrics = {"raw_" + k: float(v) for k, v in self.ground_metrics(verts, data).items()}
        if self.hands_enabled:
            from utils.body import final_contact_refinement
            decoded = final_contact_refinement(self, decoded, data)
        return decoded

    def forward(self, data):
        if not self.training:
            generated = self.sample(data)
            extra = {}
            if getattr(self, 'swing_enabled', False):
                verts, joints, native = self._decode_smpl(generated, return_native=True)
                extra['pred_native'] = native
            else:
                verts, joints = self._decode_smpl(generated)
            return {"pred_x": generated, "pred_cam_t": generated[..., self.pose_dim + self.shape_dim:self.pose_dim + self.shape_dim + self.trans_dim].unsqueeze(2),
                    "pred_pose6d": generated[..., :self.pose_dim].unsqueeze(2),
                    "pred_shape": generated[..., self.pose_dim:self.pose_dim + self.shape_dim].unsqueeze(2),
                    "pred_verts": verts.unsqueeze(2), "pred_joints": joints.unsqueeze(2), **extra}

        x_gt = self._encode_motion(data)
        if getattr(self,'hand_fit_enabled',False):
            from mix.motion.gait.palm_supervision import prepare_hand_supervision
            prepare_hand_supervision(self,data,x_gt)
        x0 = (x_gt - self.global_mean) / self.global_std
        B, T = x0.shape[:2]
        indices = torch.randint(0, self.num_timesteps, (B,), device=x0.device)
        t = indices.float() / self.num_timesteps
        if self.round6_revised_enabled:
            # Include autonomous-start states instead of excluding t=1.
            high = torch.rand_like(t) < .25
            t = torch.where(high, .85 + .15 * torch.rand_like(t), t)
        t_expand = t.view(B, 1, 1)
        epsilon = torch.randn_like(x0)
        x_t = (1 - (1 - self.sigma_min) * t_expand) * x0 + t_expand * epsilon
        target_velocity = epsilon - (1 - self.sigma_min) * x0
        pred_velocity = self._predict_velocity(x_t, data, t)
        from mix.motion.gait.plan_aligned_flow import enabled as aligned_flow, target as aligned_target
        if aligned_flow(self):
            # The first pass supplies the predicted instruction, never a GT
            # plan. Rebuild the leg noise bridge using its detached GT motion
            # demonstration. Pin that SAME plan on the supervised second pass.
            plan=self.last_gait_plan
            aligned_gt,teacher=aligned_target(self,data,plan,x_gt)
            self.last_plan_aligned_gt=aligned_gt.detach()
            x0=(aligned_gt-self.global_mean)/self.global_std
            x_t=(1-(1-self.sigma_min)*t_expand)*x0+t_expand*epsilon
            target_velocity=epsilon-(1-self.sigma_min)*x0
            data=dict(data,_fixed_gait_plan=plan,_gt_plan_teacher=teacher)
            pred_velocity=self._predict_velocity(x_t,data,t)
        x0_hat_norm = x_t - t_expand * pred_velocity
        pred_x = self._decode_motion(x0_hat_norm, frame_valid=data.get("frame_valid"))
        native = target_native = None
        if self.hands_enabled and self.reuse_motion_decodes:
            from utils.body import native_from_motion
            verts, joints, native = self._decode_smpl(pred_x, return_native=True)
            with torch.no_grad():
                if self.round6_enabled and 'native_joints' in data:
                    target_native=data['native_joints']
                else:
                    _, target_native = native_from_motion(self, x_gt, vertices=False)
        else:
            verts, joints = self._decode_smpl(pred_x)
        contact_loss = self._contact_loss(pred_x, data, t) * self.contact_loss_weight
        constraint_losses = self.motion_constraint_losses(pred_x, x_gt, data, t,
                                                        native=native, target_native=target_native)
        transition_losses = self.transition_losses(pred_x, x_gt, data, t,
                                                  native=native, target_native=target_native)
        root_loss = self._root_smooth_loss(pred_x, data) * self.root_vel_smooth_weight
        pose_loss = self._pose_smooth_loss(pred_x, data) * self.pose_temporal_smooth_weight
        ground_penetration = self._ground_penetration_loss(verts, data, t)
        ground_floating = self._ground_floating_loss(verts, data, t)
        physical_native = physical_vertices = None
        if self.locomotion_enabled or self.collision_extended:
            # Share physical geometry with detached shape across foot, path,
            # hand and extended collision losses; preserve original body losses.
            from utils.body import native_from_motion
            start=self.pose_dim
            physical=torch.cat((pred_x[...,:start],pred_x[...,start:start+10].detach(),pred_x[...,start+10:]),-1)
            physical_vertices,physical_native=native_from_motion(self,physical,vertices=self.collision_extended)
        object_penetration = self._object_penetration_loss(pred_x, data, t, vertices=physical_vertices)
        locomotion_losses = {}
        if self.locomotion_enabled:
            from mix.motion.gait.locomotion import locomotion_losses as compute_locomotion
            locomotion_losses=compute_locomotion(self,pred_x,x_gt,data,t,native=physical_native,target_native=target_native)
            if aligned_flow(self):
                from mix.motion.gait.plan_aligned_flow import loss as aligned_flow_loss
                flow_leg=aligned_flow_loss(self,pred_velocity,target_velocity,data['frame_valid'])
                locomotion_losses['gait_execution_loss']=locomotion_losses['gait_execution_loss']+flow_leg
                self.last_aligned_leg_flow_loss=float(flow_leg.detach())
        hand_losses = {}
        if self.round6_enabled:
            if self.round6_revised_enabled:
                from mix.motion.gait.palm_supervision import losses as round6_losses
            else:
                from mix.motion.gait.interaction_losses import losses as round6_losses
            hand_losses=round6_losses(self,pred_x,x_gt,data,t,physical_native,target_native)
        elif self.hands_enabled:
            from utils.body import hand_training_losses
            hand_losses = hand_training_losses(self, pred_x, x_gt, data, t, target_native=target_native,
                                               physical_native=physical_native)
        posture_losses = self.posture_losses(pred_x,x_gt,data,t,native=physical_native,target_native=target_native)
        if getattr(self,'interaction_safety_enabled',False):
            from mix.motion.gait.interaction_safety import losses as safety_losses
            posture_losses.update(safety_losses(self,pred_x,data,t,physical_vertices,physical_native))
        if getattr(self, 'generated_spacing_enabled', False):
            from mix.motion.gait.generated_spacing import generated_spacing_losses
            spacing_v,spacing_n=verts,native
            if getattr(self,'unified_body_spacing_enabled',False):
                spacing_v,spacing_n=physical_vertices,physical_native
            posture_losses.update(generated_spacing_losses(
                self,pred_x,x_gt,data,t,spacing_v,spacing_n,target_native))
        if getattr(self, 'temporal_training_enabled', False):
            from mix.motion.objectives.temporal import dynamics_losses
            posture_losses.update(dynamics_losses(self,pred_x,x_gt,physical_native,target_native,data,t))
        return {
            "pred_u_t": pred_velocity,
            "u_t": target_velocity,
            "pred_x": pred_x,
            "pred_pose6d": pred_x[..., :self.pose_dim].unsqueeze(2),
            "pred_shape": pred_x[..., self.pose_dim:self.pose_dim + self.shape_dim].unsqueeze(2),
            "pred_cam_t": pred_x[..., self.pose_dim + self.shape_dim:self.pose_dim + self.shape_dim + self.trans_dim].unsqueeze(2),
            "pred_joints": joints.unsqueeze(2), "pred_verts": verts.unsqueeze(2),
            "pred_native": native,
            "contact_loss": contact_loss, "penetration_loss": object_penetration,
            "root_vel_smooth_loss": root_loss, "pose_temporal_smooth_loss": pose_loss,
            "ground_penetration_loss": ground_penetration,
            "ground_floating_loss": ground_floating,
            **constraint_losses,
            **transition_losses,
            **hand_losses,
            **locomotion_losses,
            **posture_losses,
        }
