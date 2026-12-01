import torch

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
        from mix.motion.pair.foot_teacher import constrain_teacher
        aligned_gt,teacher=constrain_teacher(self,aligned_gt,teacher,data)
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
