import torch

from model.coordination import CoordinatedDoubleMotionModel

from model.foot_support import FootSafeDoubleMotionModel

from mix.motion.objectives import feasibility as feasibility_objectives
from utils import foot_geometry as foot_pose

TRAINABLE=('motion_embed.','time_mlp.','blocks.','out.','gait_plan_project.',
    'joint_sparse_project.','joint_sparse_spatial.','gait_landing_adjust.',
    'plan_input.','plan_global.','plan_temporal.','plan_head.','plan_project.','partner_plan.',
    'event_book_head.','event_book_executor.')

def configure_trainable(model):
    for name,parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(TRAINABLE))
    for prefix in ('event_book_head.','event_book_executor.','plan_head.','joint_sparse_spatial.'):
        params=[p for n,p in model.named_parameters() if n.startswith(prefix)]
        if not params or not all(p.requires_grad for p in params):
            raise RuntimeError('Required planner frozen or missing: '+prefix)

class FeasibleDoubleMotionModel(CoordinatedDoubleMotionModel):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        cfg=kwargs['config']
        self.double_v5_weights=dict(cfg.double_v5_weights)
        self.double_v5_settings=dict(cfg.double_v5_settings)
        self.double_v5_limits=dict(cfg.double_v5_limits)
        self.posture_loss_names+=tuple('v5_'+k for k in self.double_v5_weights)
        configure_trainable(self)

    def posture_losses(self,x,gt,data,t,native,target_native):
        # Skip v4 coordination; v5 owns the repaired support and actor reductions.
        result=FootSafeDoubleMotionModel.posture_losses(self,x,gt,data,t,native,target_native)
        result.update(feasibility_objectives.losses(self,x,native,data))
        return result

    @torch.no_grad()
    def sample(self,data,steps=None,seed=None):
        if 'motion_frame' not in data:raise ValueError('Fixed world frame required')
        steps=int(steps or self.sampling_num_steps)
        b,t=data['obj_bps'].shape[:2]
        generator=torch.Generator(device=data['obj_bps'].device)
        if seed is not None:generator.manual_seed(int(seed))
        x=torch.randn(b,t,self.input_feats,device=data['obj_bps'].device,dtype=data['obj_bps'].dtype,generator=generator)
        self.last_contact_metrics={};self.last_hand_metrics={};self.last_grounding_metrics={}
        for step in range(steps):
            time=x.new_full((b,),1-step/steps)
            velocity=self._predict_velocity(x,data,time)
            velocity=self._guided_velocity(x,velocity,data,time,step,steps)
            x=x-velocity/steps
        decoded=self._decode_motion(x,frame_valid=data['frame_valid'])
        self.last_pre_solver_motion=decoded.detach().clone()
        self.last_raw_foot_metrics=foot_pose.metrics(self.last_raw_foot_motion,data['frame_valid'],self.foot_pose_center,self.foot_pose_radius)
        if self.coordination_solver_variant=='v5b':
            from mix.motion.refinement.reach_solver import closed_loop
        else:
            from mix.motion.refinement.support_solver import closed_loop
        result=self.constrain_motion(closed_loop(self,decoded,data))
        _,aux=self._decode_smpl(result);result[...,325:]=aux.flatten(-2)
        self.last_foot_metrics=foot_pose.metrics(result,data['frame_valid'],self.foot_pose_center,self.foot_pose_radius)
        if self.last_foot_metrics['outside_rate']!=0:raise RuntimeError('Foot projection failed')
        return result
