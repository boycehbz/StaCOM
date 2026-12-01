import torch

from model.interaction_root import RepairedDoubleMotionModel

from utils import foot_geometry as foot_pose

class FootSafeDoubleMotionModel(RepairedDoubleMotionModel):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        cfg=kwargs['config']
        limits=cfg.foot_pose_limits
        if limits['joint_ids']!=list(foot_pose.JOINTS):raise ValueError('Wrong foot joint convention')
        self.register_buffer('foot_pose_center',torch.deg2rad(torch.tensor(limits['center_deg'])),persistent=False)
        self.register_buffer('foot_pose_radius',torch.deg2rad(torch.tensor(limits['radius_deg'])),persistent=False)
        self.foot_pose_weights=dict(cfg.foot_pose_weights)
        self.leg_flow_weight=float(cfg.leg_flow_weight)
        self.posture_loss_names+=('foot_aligned_flow','foot_local_pose','foot_local_limit','foot_local_velocity')
        self.last_raw_foot_motion=None
        self.last_foot_metrics={}
        if getattr(cfg,'freeze_step_planner',False):
            trainable=('motion_embed.','time_mlp.','blocks.','out.',
                       'gait_plan_project.','joint_sparse_project.')
            for name,parameter in self.named_parameters():
                parameter.requires_grad_(name.startswith(trainable))

    def constrain_motion(self,x):
        return foot_pose.project(x,self.foot_pose_center,self.foot_pose_radius)

    def rotations(self,x):
        # Every shared FK/objective/solver consumer sees the SAME feasible
        # rotations. A solver cannot earn a lower score with an invalid foot.
        return foot_pose.constrain_rotations(super().rotations(x),self.foot_pose_center,self.foot_pose_radius)

    def _decode_smpl(self,x,return_native=False):
        # This shared decoder otherwise bypasses model.rotations.
        return super()._decode_smpl(self.constrain_motion(x),return_native=return_native)

    def _decode_motion(self,x_norm,static_shape=True,frame_valid=None):
        raw=super()._decode_motion(x_norm,static_shape=static_shape,frame_valid=frame_valid)
        self.last_raw_foot_motion=raw
        return self.constrain_motion(raw)

    def foot_losses(self,raw,data):
        teacher=data.get('_gt_plan_teacher')
        if teacher is None:
            teacher=getattr(self,'last_plan_gt_teacher',None)
        if teacher is None:raise RuntimeError('Foot supervision requires the current plan teacher')
        return foot_pose.losses(raw,teacher['teacher_motion'],data['frame_valid'],
            self.foot_pose_center,self.foot_pose_radius,self.foot_pose_weights)

    def posture_losses(self,x,gt,data,t,native,target_native):
        # Save before the inherited teacher utilities can decode other inputs.
        raw=self.last_raw_foot_motion
        result=super().posture_losses(x,gt,data,t,native,target_native)
        result.update(self.foot_losses(raw,data))
        return result

    def forward(self,data):
        from mix.motion.pair.forward_baseline import forward
        result=forward(self,data)
        if self.training:
            result.update(self.pair_losses(result['pred_native'],data))
            from mix.motion.gait.plan_aligned_flow import loss
            leg=loss(self,result['pred_u_t'],result['u_t'],data['frame_valid'])
            # Remove the inherited implicit weight1, then log/weight this
            # independently. The trainer sums each name exactly once.
            result['gait_execution_loss']=result['gait_execution_loss']-leg
            result['foot_aligned_flow_loss']=self.leg_flow_weight*leg
        return result

    @torch.no_grad()
    def sample(self,data,steps=None,seed=None):
        # Shared solver scores bounded FK via rotations/_decode_smpl above.
        # Materialize that same pose for external SMPL/render consumers.
        result=super().sample(data,steps=steps,seed=seed)
        self.last_raw_foot_metrics=foot_pose.metrics(self.last_raw_foot_motion,
            data['frame_valid'],self.foot_pose_center,self.foot_pose_radius)
        result=self.constrain_motion(result)
        _,aux=self._decode_smpl(result)
        result[...,325:]=aux.flatten(-2)
        self.last_foot_metrics=foot_pose.metrics(result,data['frame_valid'],self.foot_pose_center,self.foot_pose_radius)
        if self.last_foot_metrics['outside_rate']!=0:
            raise RuntimeError('Foot constraint failed after final refinement')
        return result
