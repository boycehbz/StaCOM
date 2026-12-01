import math

import torch

from utils.rotation_conversions import (
    rotation_6d_to_matrix, matrix_to_rotation_6d, matrix_to_axis_angle,
    axis_angle_to_matrix,
)

class MotionConstraints:
    constraint_names = ("rotation_unit", "rotation_orth", "root_rotation", "body_rotation",
                        "root_position", "root_velocity", "root_turn")

    def init_constraints(self, config):
        self.constraints_enabled = bool(getattr(config, "constraints_enabled", True))
        self.constraint_time_power = float(getattr(config, "constraint_time_power", 2.0))
        for name, default in zip(self.constraint_names, (100., 100., 30., 100., 5., 10., 30.)):
            setattr(self, name + "_weight", float(getattr(config, name + "_weight", default)))
        self.contact_tolerance_m = float(getattr(config, "contact_tolerance_m", .02))
        self.contact_huber_delta_m = float(getattr(config, "contact_huber_delta_m", .05))
        self.contact_pose_deviation_weight = float(getattr(config, "contact_pose_deviation_weight", 1.))
        self.contact_max_step_angle_deg = float(getattr(config, "contact_max_step_angle_deg", 2.))
        self.contact_max_reference_angle_deg = float(getattr(config, "contact_max_reference_angle_deg", 15.))
        self.contact_refinement_iterations = int(getattr(config, "contact_refinement_iterations", 2))
        scales = torch.zeros(self.pose_dim//6)
        for name, ids, default_scale in (("arm", (13,14,16,17,18,19), 1.),
                                         ("wrist", (20,21), .3), ("spine", (3,6,9), .2)):
            indices = list(getattr(config, "contact_" + name + "_joints", ids))
            scale = float(getattr(config, "contact_" + name + "_scale", default_scale))
            if scale < 0 or scale > 1 or any(i not in (3,6,9,13,14,16,17,18,19,20,21) for i in indices):
                raise ValueError("Contact joints must be allowed SMPL-X upper-body indices; scale must be in [0,1]")
            if any(scales[i] != 0 for i in indices):
                raise ValueError("Contact joint groups overlap")
            scales[indices] = scale
        self.register_buffer("contact_joint_scales", scales, persistent=False)
        if self.constraint_time_power < 0 or self.contact_tolerance_m < 0 or self.contact_huber_delta_m <= 0:
            raise ValueError("Invalid constraint time/contact parameters")
        if self.contact_refinement_iterations < 1 or min(self.contact_max_step_angle_deg, self.contact_max_reference_angle_deg) <= 0:
            raise ValueError("Contact iterations and angular bounds must be positive")
        self.last_contact_metrics = {}

    def time_weight(self, t):
        weight = (1 - t).clamp(0, 1).pow(self.constraint_time_power)
        floor = getattr(self, 'physical_time_floor', 0.)
        return floor + (1 - floor) * weight

    def time_reduce(self, values, mask, t):
        # Do NOT put time weights in the denominator: that would cancel decay.
        return (values * mask * self.time_weight(t)[:, None]).sum() / mask.sum().clamp_min(1.)

    def rotations(self, x):
        return rotation_6d_to_matrix(x[..., :self.pose_dim].reshape(-1, 6)).reshape(*x.shape[:2],self.pose_dim//6,3,3)

    def world_root(self, x, data, native=None):
        rot = self.rotations(x)
        if native is None:
            native = self.smpl(x[...,self.pose_dim:self.pose_dim+10].reshape(-1,10),
                               matrix_to_axis_angle(rot).reshape(-1,self.pose_axis_dim),
                               x[...,self.pose_dim+10:self.param_dim].reshape(-1,3), joints_only=True)
            native = native.reshape(*x.shape[:2],-1,3)
        pelvis = native[:,:,0]
        obj = data.get("motion_frame", data["obj_pose"])
        return ((obj[...,:3,:3] @ pelvis[...,None]).squeeze(-1) + obj[...,:3,3],
                obj[...,:3,:3] @ rot[:,:,0])

    def motion_constraint_losses(self, x, gt, data, t, native=None, target_native=None):
        if not self.constraints_enabled:
            return {}
        mask = data.get("frame_valid", torch.ones_like(x[...,0])).to(x)
        six = x[...,:self.pose_dim].reshape(*x.shape[:2],self.pose_dim//6,6)
        a,b = six[...,:3],six[...,3:]
        rot, target = self.rotations(x), self.rotations(gt.detach())
        error = (rot-target).square().sum((-1,-2))/8
        values = {
            "rotation_unit": ((a.norm(dim=-1)-1).square()+(b.norm(dim=-1)-1).square()).mean(-1),
            "rotation_orth": (a*b).sum(-1).square().mean(-1),
            "root_rotation": error[:,:,0], "body_rotation": error[:,:,1:22].mean(-1),
        }
        if getattr(self, 'round6_revised_enabled', False) and 'wrist_label_valid' in data:
            body_mask = torch.ones_like(error[:,:,1:22])
            body_mask[:,:,-2:] = data['wrist_label_valid']
            values['body_rotation'] = (error[:,:,1:22]*body_mask).sum(-1)/body_mask.sum(-1).clamp_min(1)
        if (getattr(self, 'walk_revised_enabled', False) and
                (not getattr(self, 'step_gt_enabled', False) or getattr(self, 'v3_plan_authority_enabled', False))):
            from mix.motion.gait.walk_revised import upper_body_mean
            values['body_rotation'] = upper_body_mean(error[:,:,1:22], data)
        position, root = self.world_root(x, data, native=native)
        with torch.no_grad():
            gt_position, gt_root = self.world_root(gt, data, native=target_native)
        values["root_position"] = (position-gt_position).abs().mean(-1)
        losses = {name+"_loss": self.time_reduce(value,mask,t)*getattr(self,name+"_weight")
                  for name,value in values.items()}
        pairs = mask[:,1:]*mask[:,:-1]
        velocity = ((position[:,1:]-position[:,:-1])-(gt_position[:,1:]-gt_position[:,:-1])).abs().mean(-1)
        turn = root[:,:-1].transpose(-1,-2) @ root[:,1:]
        gt_turn = gt_root[:,:-1].transpose(-1,-2) @ gt_root[:,1:]
        losses["root_velocity_loss"] = self.time_reduce(velocity,pairs,t)*self.root_velocity_weight
        losses["root_turn_loss"] = self.time_reduce((turn-gt_turn).square().sum((-1,-2))/8,pairs,t)*self.root_turn_weight
        return losses

    def contact_input(self, x):
        # Same forward values, but direct contact gradients only reach approved
        # body outputs. Flow/other losses retain full gradients.
        scale = x.new_zeros(self.input_feats)
        scale[:self.pose_dim] = self.contact_joint_scales.repeat_interleave(6)
        return x.detach() + (x-x.detach())*scale

    @torch.no_grad()
    def motion_quality_metrics(self, x, gt, data):
        mask = data.get("frame_valid",torch.ones_like(x[...,0])).to(x)
        position, root = self.world_root(x,data)
        gt_position, gt_root = self.world_root(gt,data)
        def average(value, valid):
            return float((value*valid).sum()/valid.sum().clamp_min(1.))
        def degrees(relative):
            # Report shortest SO(3) angle in [0,180]. The shared axis-angle
            # conversion may choose an equivalent >pi quaternion branch.
            cosine = (relative.diagonal(dim1=-2,dim2=-1).sum(-1)-1)*.5
            return torch.rad2deg(torch.acos(cosine.clamp(-1,1)))
        six = x[...,:self.pose_dim].reshape(*x.shape[:2],self.pose_dim//6,6)
        a,b = six[...,:3],six[...,3:]
        first = torch.nn.functional.normalize(a,dim=-1)
        second_length = (b-(first*b).sum(-1,keepdim=True)*first).norm(dim=-1)
        pairs = mask[:,1:]*mask[:,:-1]
        turns = degrees(root[:,:-1].transpose(-1,-2)@root[:,1:])
        return {
            "world_root_position_error_m": average((position-gt_position).norm(dim=-1),mask),
            "world_root_orientation_error_deg": average(degrees(root.transpose(-1,-2)@gt_root),mask),
            "world_root_velocity_error_m_per_frame": average(((position[:,1:]-position[:,:-1])-(gt_position[:,1:]-gt_position[:,:-1])).norm(dim=-1),pairs),
            "world_root_step_max_deg": float((turns*pairs).max()) if turns.numel() else 0.,
            "rotation_second_length_min": float(torch.where(mask[...,None]>.5,second_length,torch.full_like(second_length,float('inf'))).min()) if mask.any() else 0.,
        }

    def robust_contact_loss(self, x, data, t=None, restrict=True):
        if restrict:
            x = self.contact_input(x)
        if getattr(self,'round6_enabled',False):
            from mix.motion.gait.interaction_losses import hand_geometry
            _,_,palms=hand_geometry(self,x)
            distance=(palms-data['contact_points'].squeeze(2)).norm(dim=-1)
            excess=(distance-self.contact_tolerance_m).clamp_min(0)
            delta=self.contact_huber_delta_m
            value=torch.where(excess<=delta,.5*excess.square(),delta*(excess-.5*delta))
            mask=(data['contact_valid'].squeeze(2)>.5).to(x)*data['frame_valid'][...,None]
            if t is not None:value*=self.time_weight(t)[:,None,None]
            return (value*mask).sum()/mask.sum().clamp_min(1)
        rot = self.rotations(x)
        native = self.smpl(x[...,self.pose_dim:self.pose_dim+10].reshape(-1,10), matrix_to_axis_angle(rot).reshape(-1,self.pose_axis_dim),
                           x[...,self.pose_dim+10:self.param_dim].reshape(-1,3), joints_only=True)
        palms = native[:,list(self.palm_joint_indices)].reshape(*x.shape[:2],2,3)
        distance = (palms-data["contact_points"].squeeze(2)).norm(dim=-1)
        excess = (distance-self.contact_tolerance_m).clamp_min(0)
        delta = self.contact_huber_delta_m
        value = torch.where(excess <= delta, .5*excess.square(), delta*(excess-.5*delta))
        mask = (data["contact_valid"].squeeze(2)>.5).to(x)
        mask = mask*data.get("frame_valid",torch.ones_like(x[...,0]))[...,None]
        if t is not None:
            value = value*self.time_weight(t)[:,None,None]
        return (value*mask).sum()/mask.sum().clamp_min(1.)

    @staticmethod
    def limit_vectors(vectors, bound):
        return vectors * (bound/vectors.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp(max=1.)

    def bounded_contact_clean(self, reference, data, t):
        """Two local SO(3) updates anchored to a fixed clean Flow estimate.

        Caps refer to clean-estimate rotations, not noisy ODE state rotations.
        The reference is refreshed for each ODE step; no whole-sequence cap is
        claimed across different Flow estimates.
        """
        reference = reference.detach()
        base = self.rotations(reference).detach()
        delta = torch.zeros_like(base[...,0])  # B,T,J,3 tangent increments
        scales = self.contact_joint_scales[None,None,:,None].to(reference)
        frame = data.get("frame_valid",torch.ones_like(reference[...,0]))[:,:,None,None]
        active = (data["contact_valid"]>.5).flatten(2).any(dim=-1)[:,:,None,None]
        scales = scales*frame*active
        max_step = math.radians(self.contact_max_step_angle_deg)*scales
        max_ref = math.radians(self.contact_max_reference_angle_deg)*scales
        max_actual_step = 0.
        with torch.enable_grad():
            for _ in range(self.contact_refinement_iterations):
                delta = delta.detach().requires_grad_(True)
                rotated = axis_angle_to_matrix(delta) @ base
                candidate = reference.clone()
                candidate[...,:self.pose_dim] = matrix_to_rotation_6d(rotated).flatten(-2)
                contact = self.robust_contact_loss(candidate,data,t,restrict=False)
                deviation = (rotated-base).square().sum((-1,-2))/8
                mask = (scales[...,0]>0).to(reference)
                penalty = (deviation*mask*self.time_weight(t)[:,None,None]).sum()/mask.sum().clamp_min(1.)
                objective = self.sampling_contact_guidance_weight*contact + self.contact_pose_deviation_weight*penalty
                gradient = torch.autograd.grad(objective,delta)[0]
                update = self.limit_vectors(-gradient*scales,max_step)
                next_delta = self.limit_vectors(delta.detach()+update,max_ref)
                max_actual_step = max(max_actual_step,float((next_delta-delta.detach()).norm(dim=-1).max()))
                delta = next_delta
        result = reference.clone()
        final_rotation = axis_angle_to_matrix(delta) @ base
        # Preserve the reference 6D magnitudes and parallel component. Merely
        # canonicalizing a short vector after a tiny angular correction would
        # introduce an unrelated large Euclidean ODE update.
        original_six = reference[...,:self.pose_dim].reshape(*reference.shape[:2],self.pose_dim//6,6)
        a,b = original_six[...,:3],original_six[...,3:]
        length = a.norm(dim=-1,keepdim=True)
        parallel = (b*base[...,0,:]).sum(-1,keepdim=True)
        perpendicular = (b-parallel*base[...,0,:]).norm(dim=-1,keepdim=True)
        encoded = torch.cat((length*final_rotation[...,0,:],
                             parallel*final_rotation[...,0,:]+perpendicular*final_rotation[...,1,:]),dim=-1).flatten(-2)
        # Don't canonicalize untouched 6D fields: preserve exact root and all
        # forbidden channels, including zero-time/no-contact frames.
        changed = (delta.norm(dim=-1)>0).repeat_interleave(6,dim=-1)
        result[...,:self.pose_dim] = torch.where(changed,encoded,reference[...,:self.pose_dim])
        self.last_contact_metrics = {"max_clean_step_deg": math.degrees(max_actual_step),
                                     "max_clean_reference_deg": math.degrees(float(delta.norm(dim=-1).max()))}
        return result.detach()

    def constrained_guided_velocity(self, x, velocity, data, t, step, steps):
        base_velocity = velocity.detach()
        if self.sampling_use_temporal_guidance and step < steps-2 and x.shape[1]>1:
            with torch.enable_grad():
                leaf = x.detach().requires_grad_(True)
                grad = torch.autograd.grad(self._temporal_sampling_loss(leaf,data),leaf)[0]
            from mix.motion.refinement.leg_postprocess import guidance
            base_velocity = base_velocity + self.sampling_temporal_guidance_weight*(step/steps)*guidance(self,grad.detach())
        if not self.sampling_use_contact_guidance or not (data["contact_valid"]>.5).any() or not self.time_weight(t).any():
            return base_velocity
        # Keep the reference tied to Flow alone. Temporal correction is added
        # independently and is not covered by contact-only angle bounds.
        clean_norm = x-t[:,None,None]*velocity.detach()
        clean = self._decode_motion(clean_norm,frame_valid=data.get("frame_valid"))
        corrected = self.bounded_contact_clean(clean,data,t)
        difference = (clean-corrected)/self.global_std
        from mix.motion.refinement.leg_postprocess import guidance
        return base_velocity + guidance(self,difference)/t[:,None,None].clamp_min(1e-6)
