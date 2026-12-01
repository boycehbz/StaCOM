import torch

from utils import foot_geometry as foot_pose

from model.feasibility import FeasibleDoubleMotionModel

from mix.motion.objectives import terminal as terminal_objectives

class TerminalDoubleMotionModel(FeasibleDoubleMotionModel):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.double_v6_weights=dict(kwargs['config'].double_v6_weights)
        self.posture_loss_names+=tuple('v6_'+k for k in self.double_v6_weights)
    def posture_losses(self,x,gt,data,t,native,target_native):
        out=super().posture_losses(x,gt,data,t,native,target_native)
        out.update(terminal_objectives.losses(self,x,native,data))
        return out

    @torch.no_grad()
    def sample(self,data,steps=None,seed=None):
        if 'motion_frame' not in data:raise ValueError('Fixed world frame required')
        diagnostic_export=bool(getattr(self,'diagnostic_export_failed_quality',False))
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
            # Same insertion point as the single-person sampler: leave one
            # Flow step to settle the black-box CMA correction.
            if step == steps-2 and callable(data.get('physics_refiner')):
                x=data['physics_refiner'](x).detach()
        decoded=self._decode_motion(x,frame_valid=data['frame_valid'])
        self.last_unsmoothed_motion=decoded.detach().clone()
        self.last_temporal_smoothing=dict(enabled=False,sigma_frames=0.)
        sigma=float(getattr(self,'diagnostic_temporal_smoothing_sigma_frames',0.))
        if getattr(self,'repair_v11_enabled',False):
            from mix.motion.refinement.pose import smooth
            decoded=smooth(self,decoded,data)
        elif sigma>0:
            from mix.motion.pair.temporal_contact import smooth_motion
            decoded=self.constrain_motion(smooth_motion(self,decoded,data,sigma))
        self.last_pre_solver_motion=decoded.detach().clone()
        self.last_raw_foot_metrics=foot_pose.metrics(self.last_raw_foot_motion,data['frame_valid'],self.foot_pose_center,self.foot_pose_radius)
        from mix.motion.refinement.terminal_solver import closed_loop
        result=self.constrain_motion(closed_loop(self,decoded,data))
        if getattr(self,'repair_v11_enabled',False):
            from mix.motion.refinement.pose import execute
            from mix.motion.pair.ground_contact import repair
            self.last_before_v11_execution=result.detach().clone()
            result=execute(self,result,data)
            result,ground_report=repair(self,result,data)
            self.last_v11_execution['ground_repair']=ground_report
            if getattr(self,'_v35_postprocess_projection',False):
                from mix.motion.objectives.constraint_completion import audit_final
                report=audit_final(self,result,data)
                self.last_v11_execution['final_constraints_v35']=report
                if not report['passed'] and not diagnostic_export:
                    raise RuntimeError('V35 complete final audit failed; export blocked: '+', '.join(report['failed_checks']))
            if getattr(self,'upper_body_v21_enabled',False):
                from mix.motion.refinement.upper_body import audit as upper_audit
                upper_report=report['upper'] if getattr(self,'_v35_postprocess_projection',False) else upper_audit(self,result,data)
                self.last_v11_execution['final_upper_body']=upper_report
                if not upper_report['passed'] and not diagnostic_export:
                    raise RuntimeError('Final upper-body audit failed; export blocked: '+str(upper_report))
            if getattr(self,'leg_chain_v20_enabled',False):
                from mix.motion.refinement.leg_chain import audit as leg_audit
                leg_report=report['leg'] if getattr(self,'_v35_postprocess_projection',False) else leg_audit(self,result,data)
                self.last_v11_execution['final_leg_chain']=leg_report
                if not leg_report['passed'] and not diagnostic_export:
                    raise RuntimeError('Final leg-chain separation failed; export blocked: '+str(leg_report))
            from mix.motion.pair.continuity import audit
            continuity=report['continuity'] if getattr(self,'_v35_postprocess_projection',False) else audit(result,data['frame_valid'],self.motion_fps)
            self.last_v11_execution['final_continuity']=continuity
            if not continuity['passed'] and not diagnostic_export:
                raise RuntimeError('Final double motion has discontinuous joints/root; export blocked: '+str(continuity))
            from mix.motion.refinement.board_support import audit as support_audit
            obstacle=report['solid_support'] if getattr(self,'_v35_postprocess_projection',False) else support_audit(self,result,data,self.last_v11_phase)
            self.last_v11_execution['final_solid_support']=obstacle
            if not obstacle['passed'] and not diagnostic_export:
                raise RuntimeError('Final support feet overlap low solid footprint; export blocked: '+str(obstacle))
            self.last_closed_loop_metrics['v11']=self.last_v11_execution
        if getattr(self,'absolute_ground_enabled',False):
            from mix.motion.pair.ground_contact import sole_heights,summarize
            audit=summarize(sole_heights(self,result,data)[0],data['frame_valid'])
            self.last_closed_loop_metrics['absolute_ground']=dict(self.last_absolute_ground,export_audit=audit)
            if any(r['penetration_max_m']>.0005 for r in audit) and not diagnostic_export:
                raise RuntimeError('Final foot projection reintroduced floor penetration')
        _,aux=self._decode_smpl(result);result[...,325:]=aux.flatten(-2)
        self.last_foot_metrics=foot_pose.metrics(result,data['frame_valid'],self.foot_pose_center,self.foot_pose_radius)
        if self.last_foot_metrics['outside_rate']!=0 and not diagnostic_export:raise RuntimeError('Foot projection failed')
        if not torch.isfinite(result).all():raise RuntimeError('Non-finite motion cannot be exported')
        return result
