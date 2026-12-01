import torch

from model.foot_support import FootSafeDoubleMotionModel

from mix.motion.pair import coordination
from utils import foot_geometry as foot_pose

class CoordinatedDoubleMotionModel(FootSafeDoubleMotionModel):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        cfg=kwargs['config']
        self.coordination_weights=dict(cfg.coordination_weights)
        self.actual_root_solver_weight=cfg.actual_root_solver_weight
        self.coordination_solver_variant=getattr(cfg,'coordination_solver_variant','v4')
        self.posture_loss_names+=tuple(self.coordination_weights)
        # Preserve pretrained geometry/buffers; unfreeze the actual planning
        # modules as well as execution, without opening the SMPL decoder.
        trainable=('motion_embed.','time_mlp.','blocks.','out.','gait_plan_project.',
                   'joint_sparse_project.','joint_sparse_spatial.','gait_landing_adjust.',
                   'plan_input.','plan_global.','plan_temporal.','plan_head.',
                   'plan_project.','partner_plan.')
        for name,parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith(trainable))

    def posture_losses(self,x,gt,data,t,native,target_native):
        values=super().posture_losses(x,gt,data,t,native,target_native)
        values.update(coordination.losses(self,x,native,data))
        return values

    @torch.no_grad()
    def sample(self,data,steps=None,seed=None):
        # Same noise, velocity and guidance as the shared sampler; explicit
        # dispatch replaces only the solver, without monkey-patching globals.
        if 'motion_frame' not in data:raise ValueError('v4 requires a fixed world motion_frame')
        steps=int(steps or self.sampling_num_steps)
        b,t=data['obj_bps'].shape[:2]
        generator=torch.Generator(device=data['obj_bps'].device)
        if seed is not None:generator.manual_seed(int(seed))
        x=torch.randn(b,t,self.input_feats,device=data['obj_bps'].device,
                      dtype=data['obj_bps'].dtype,generator=generator)
        self.last_contact_metrics={};self.last_hand_metrics={};self.last_grounding_metrics={}
        for step in range(steps):
            time=x.new_full((b,),1-step/steps)
            velocity=self._predict_velocity(x,data,time)
            velocity=self._guided_velocity(x,velocity,data,time,step,steps)
            x=x-velocity/steps
            if step==steps-2 and callable(data.get('physics_refiner')):
                x=data['physics_refiner'](x).detach()
        decoded=self._decode_motion(x,frame_valid=data['frame_valid'])
        self.last_pre_solver_motion=decoded.detach().clone()
        self.last_raw_foot_metrics=foot_pose.metrics(self.last_raw_foot_motion,
            data['frame_valid'],self.foot_pose_center,self.foot_pose_radius)
        if self.coordination_solver_variant=="v4b":
            from mix.motion.refinement.root_follow_solver import closed_loop
        else:
            from mix.motion.refinement.root_solver import closed_loop
        result=closed_loop(self,decoded,data)
        result=self.constrain_motion(result)
        _,aux=self._decode_smpl(result);result[...,325:]=aux.flatten(-2)
        self.last_foot_metrics=foot_pose.metrics(result,data['frame_valid'],self.foot_pose_center,self.foot_pose_radius)
        if self.last_foot_metrics['outside_rate']!=0:raise RuntimeError('Final foot constraint failed')
        return result
