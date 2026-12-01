from pathlib import Path

import numpy as np

import torch

from torch import nn

import torch.nn.functional as F

from mix.motion.gait.locomotion import support_pairs, world_points

from utils.rotation_conversions import rotation_6d_to_matrix, matrix_to_rotation_6d

PLAN_NAMES=('plan_position','plan_rotation','plan_velocity','plan_turn','plan_support','plan_geometry')

POSTURE_NAMES=('plan_root_consistency','joint_envelope','torso_coordination','body_angular_velocity',
               'body_angular_acceleration','stance_orientation')

def bend_coordination_loss(model, x, gt, data, native, target_native, t=None):
    """Teach planted-foot bends without imposing GT leg phase on walking."""
    from mix.motion.gait.root_landing_plan import planted_feet_mask
    target=world_points(target_native.detach(),data)
    pred=world_points(native,data)
    valid=data['frame_valid'].to(x)
    settings=model.v3_plan_authority_settings
    planted=planted_feet_mask(target[:,:,60:66],valid,model.motion_fps,settings,
                             data.get('ground_height',model.ground_height))
    torso=target[:,:,12]-target[:,:,0]
    angle=torch.atan2(torso[...,[0,2]].norm(dim=-1),torso[...,1].clamp_min(.01))
    bend=((angle-torch.deg2rad(angle.new_tensor(12.))) /
          torch.deg2rad(angle.new_tensor(13.))).clamp(0,1)
    mask=planted*bend
    # The pelvis can shift for balance. Compare the leg/spine chain in its frame.
    joints=(1,2,3,4,5,6,7,8,9,12,13,14,16,17,18,19,20,21)
    relative=pred[:,:,joints]-pred[:,:,0,None]
    reference=target[:,:,joints]-target[:,:,0,None]
    joint_error=F.smooth_l1_loss(relative,reference,beta=.05,reduction='none').mean((-1,-2))/.05
    rot=model.rotations(x)[:,:,joints]
    gtrot=model.rotations(gt.detach())[:,:,joints]
    rotation_error=(rot-gtrot).square().sum((-1,-2)).mean(-1)/8
    weight=1. if t is None else model.time_weight(t)[:,None]
    return ((joint_error+rotation_error)*mask*weight).sum()/mask.sum().clamp_min(1)

def support_targets(feet, frame, fps=30., height=.04, speed=.15, floor=0.):
    """Six surface-point support labels, with padding/isolated frames excluded."""
    pair=support_pairs(feet,frame,fps,height,speed,floor)
    support=torch.zeros_like(feet[...,0],dtype=torch.bool)
    support[:,:-1]|=pair;support[:,1:]|=pair
    valid_pair=(frame[:,1:]*frame[:,:-1])>.5
    valid=torch.zeros_like(frame,dtype=torch.bool)
    valid[:,:-1]|=valid_pair;valid[:,1:]|=valid_pair
    return support.to(feet),valid.to(feet)

def envelope_values(rotations, indices, mean, precision, threshold):
    value=rotations[:,:,indices].flatten(-2)-mean
    distance=torch.einsum('btji,jik,btjk->btj',value,precision,value)
    # Broad data-derived envelope, not a claim of anatomical hard limits.
    return (distance/threshold.clamp_min(1e-4)-1).clamp_min(0)

class MotionPosture:
    def init_posture(self,config):
        self.posture_enabled=bool(getattr(config,'posture_enabled',False))
        self.root_plan_enabled=bool(getattr(config,'root_plan_enabled',True))
        self.posture_loss_names=PLAN_NAMES+POSTURE_NAMES if self.posture_enabled else ()
        self.last_motion_plan=None
        if not self.posture_enabled:return
        if not self.hands_enabled or not self.locomotion_enabled:
            raise ValueError('Round5 requires hands and world locomotion supervision')
        defaults=(10.,10.,.5,.05,2.,.5, 2.,1.,5.,.05,.001,.5)
        for name,default in zip(self.posture_loss_names,defaults):
            value=float(getattr(config,name+'_weight',default))
            if not np.isfinite(value) or value<0:raise ValueError(name)
            setattr(self,name+'_weight',value)
        if getattr(self, 'round9_enabled', False):
            self.posture_loss_names = tuple(n for n in self.posture_loss_names
                                            if n not in ('plan_support', 'stance_orientation'))
        self.bend_coordination_enabled=bool(getattr(config,'bend_coordination_enabled',False))
        self.bend_coordination_weight=float(getattr(config,'bend_coordination_weight',3.))
        if not np.isfinite(self.bend_coordination_weight) or self.bend_coordination_weight<0:
            raise ValueError('Invalid bend coordination weight')
        if self.bend_coordination_enabled:
            if not getattr(config,'round9_enabled',False):
                raise ValueError('Bend coordination requires round9 planted-foot supervision')
            self.posture_loss_names += ('bend_coordination',)
        keys = ('joints', 'mean', 'precision', 'threshold')
        checkpoint_buffers = getattr(config, 'checkpoint_buffers', None)
        if checkpoint_buffers is None:
            with np.load(Path(config.posture_prior_path), allow_pickle=False) as prior:
                for key in keys:
                    self.register_buffer('posture_prior_' + key, torch.from_numpy(prior[key].copy()))
        else:
            for key in keys:
                name = 'posture_prior_' + key
                self.register_buffer(name, checkpoint_buffers[name])
        if not torch.isfinite(self.posture_prior_precision).all() or not (self.posture_prior_threshold>0).all():
            raise ValueError('Invalid posture envelope')
        self.plan_input=nn.Sequential(nn.LayerNorm(self.latent_dim),nn.Linear(self.latent_dim,128),nn.SiLU())
        self.plan_global=nn.Linear(256,128)
        self.plan_temporal=nn.ModuleList([
            nn.Sequential(nn.Conv1d(128,128,5,padding=2*d,dilation=d),nn.SiLU(),nn.Conv1d(128,128,1))
            for d in (1,2,4)])
        plan_dim = 9 if getattr(self, 'round9_enabled', False) else 15
        self.plan_head=nn.Linear(128,plan_dim) # pelvis3 + root6D (+ legacy support6)
        nn.init.normal_(self.plan_head.weight,std=.001)
        nn.init.zeros_(self.plan_head.bias)
        with torch.no_grad():self.plan_head.bias[3:9]=torch.tensor([1.,0.,0.,0.,1.,0.])
        self.plan_project=nn.Sequential(nn.Linear(plan_dim,128),nn.SiLU(),nn.Linear(128,self.latent_dim))

    def posture_condition(self,condition,objects,data):
        if not self.posture_enabled or not self.root_plan_enabled:
            self.last_motion_plan=None
            return condition,objects
        frame=data.get('frame_valid',torch.ones_like(condition[...,0])).to(condition)
        hidden=self.plan_input(self.sequence_pos_encoder(condition+objects))*frame[...,None]
        pooled=(hidden*frame[...,None]).sum(1)/frame.sum(1,keepdim=True).clamp_min(1)
        hidden=self.plan_global(torch.cat((hidden,pooled[:,None].expand_as(hidden)),-1))*frame[...,None]
        hidden=hidden.transpose(1,2)
        for block in self.plan_temporal:
            hidden=(hidden+block(hidden))*frame[:,None]
        output=self.plan_head(hidden.transpose(1,2))
        rotation=rotation_6d_to_matrix(output[...,3:9].reshape(-1,6)).reshape(*frame.shape,3,3)
        # The origin removes arbitrary world translation; world orientation is
        # retained so the model can plan turns independently of object turns.
        first=(frame>.5).long().argmax(1);batch=torch.arange(len(frame),device=frame.device)
        origin=data.get('motion_frame',data['obj_pose'])[batch,first,:3,3][:,None]
        world_position=output[...,:3]+origin
        obj=data.get('motion_frame', data['obj_pose'])
        local_position=torch.einsum('btji,btj->bti',obj[...,:3,:3],world_position-obj[...,:3,3])
        local_rotation=obj[...,:3,:3].transpose(-1,-2)@rotation
        features=torch.cat((local_position,matrix_to_rotation_6d(local_rotation)),-1)
        if not getattr(self, 'round9_enabled', False):
            features=torch.cat((features,output[...,9:].sigmoid()),-1)
        # This experiment teaches the planner from its existing root targets.
        # Leg statistics/AMP must not revise the plan through conditioning.
        if getattr(self, 'walk_revised_enabled', False):
            features = features.detach()
        embedding=self.plan_project(features)*frame[...,None]
        self.last_motion_plan=dict(position=world_position,rotation=rotation,
                                   rotation6d=output[...,3:9])
        if not getattr(self, 'round9_enabled', False):
            self.last_motion_plan['support_logits']=output[...,9:]
        return condition+embedding,objects+embedding

    def posture_losses(self,x,gt,data,t,native,target_native):
        if not self.posture_enabled:return {}
        plan=self.last_motion_plan
        if self.root_plan_enabled and plan is None:raise RuntimeError('Build the motion plan before losses')
        frame=data['frame_valid'].to(x);pair=frame[:,1:]*frame[:,:-1]
        triple=pair[:,1:]*frame[:,:-2];fps=self.motion_fps
        pred=world_points(native,data);target=world_points(target_native.detach(),data)
        rot=self.rotations(x);gtrot=self.rotations(gt.detach())
        gtroot=data.get('motion_frame', data['obj_pose'])[...,:3,:3]@gtrot[:,:,0]
        predroot=data.get('motion_frame', data['obj_pose'])[...,:3,:3]@rot[:,:,0]
        def average(value,mask,denoise=False):
            weight=self.time_weight(t).reshape(len(x),*([1]*(value.ndim-1))) if denoise else 1.
            return (value*mask*weight).sum()/mask.sum().clamp_min(1.)
        huber=lambda a,b,beta:F.smooth_l1_loss(a,b,beta=beta,reduction='none').mean(-1)
        chord=lambda a,b:(a-b).square().sum((-1,-2))/8
        if not getattr(self, 'round9_enabled', False):
            support,support_valid=support_targets(target[:,:,60:66],frame,fps,self.support_height_m,
                                                  self.support_speed_mps,data.get('ground_height',self.ground_height))
        values={
            'joint_envelope':average(envelope_values(rot,self.posture_prior_joints,self.posture_prior_mean,
                                      self.posture_prior_precision,self.posture_prior_threshold).mean(-1),frame,True),
            # Relative chest/pelvis alignment: preserve GT bending and turning.
            'torso_coordination':average(chord(rot[:,:,3]@rot[:,:,6]@rot[:,:,9],
                                               gtrot[:,:,3]@gtrot[:,:,6]@gtrot[:,:,9]),frame,True),
        }
        if self.root_plan_enabled:
            a,b=plan['rotation6d'][...,:3],plan['rotation6d'][...,3:]
            geometry=(a.norm(dim=-1)-1).square()+(b.norm(dim=-1)-1).square()+(a*b).sum(-1).square()
            values.update(
                plan_position=average(huber(plan['position'],target[:,:,0],.05),frame),
                plan_rotation=average(chord(plan['rotation'],gtroot),frame),
                plan_velocity=average(huber((plan['position'][:,1:]-plan['position'][:,:-1])*fps,
                                            (target[:,1:,0]-target[:,:-1,0])*fps,.25),pair),
                plan_turn=average(huber((plan['rotation'][:,:-1].transpose(-1,-2)@plan['rotation'][:,1:]).flatten(-2)*fps,
                                        (gtroot[:,:-1].transpose(-1,-2)@gtroot[:,1:]).flatten(-2)*fps,.5),pair),
                plan_geometry=average(geometry,frame),
                plan_root_consistency=average(huber(pred[:,:,0],plan['position'].detach(),.05)
                                              +chord(predroot,plan['rotation'].detach()),frame,True))
        if self.root_plan_enabled and not getattr(self, 'round9_enabled', False):
            values['plan_support']=average(F.binary_cross_entropy_with_logits(plan['support_logits'],support,reduction='none',pos_weight=(self.support_positive_weight if getattr(self,'round6_enabled',False) else None)).mean(-1),support_valid)
        delta=rot[:,:-1,1:22].transpose(-1,-2)@rot[:,1:,1:22]
        gt_delta=gtrot[:,:-1,1:22].transpose(-1,-2)@gtrot[:,1:,1:22]
        velocity=delta.flatten(-2)*fps;gt_velocity=gt_delta.flatten(-2)*fps
        values['body_angular_velocity']=average(huber(velocity,gt_velocity,.5).mean(-1),pair,True)
        values['body_angular_acceleration']=average(huber((velocity[:,1:]-velocity[:,:-1])*fps,
                                                          (gt_velocity[:,1:]-gt_velocity[:,:-1])*fps,2.).mean(-1),triple,True)
        if data.get('_hand_fit_screened',False):
            from mix.motion.gait.hand_fit import wrist_target_mean
            values['body_angular_velocity']=average(wrist_target_mean(huber(velocity,gt_velocity,.5),data,1),pair,True)
            values['body_angular_acceleration']=average(wrist_target_mean(huber((velocity[:,1:]-velocity[:,:-1])*fps,
                (gt_velocity[:,1:]-gt_velocity[:,:-1])*fps,2.),data,2),triple,True)
        # Ankle-to-foot orientation is supervised only during GT stance. Swing
        if getattr(self, 'walk_revised_enabled', False) and (not getattr(self, 'step_gt_enabled', False)
                or getattr(self, 'v3_plan_authority_enabled', False)):
            from mix.motion.gait.walk_revised import upper_body_mean
            values['body_angular_velocity'] = average(upper_body_mean(huber(velocity,gt_velocity,.5),data,1),pair,True)
            values['body_angular_acceleration'] = average(upper_body_mean(huber((velocity[:,1:]-velocity[:,:-1])*fps,
                (gt_velocity[:,1:]-gt_velocity[:,:-1])*fps,2.),data,2),triple,True)
            # AMP owns leg shape; retain the broad envelope for the upper body.
            from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS
            keep = ~torch.isin(self.posture_prior_joints, self.posture_prior_joints.new_tensor(LEG_ROTATIONS))
            values['joint_envelope'] = average(envelope_values(rot,self.posture_prior_joints[keep],
                self.posture_prior_mean[keep],self.posture_prior_precision[keep],
                self.posture_prior_threshold[keep]).mean(-1),frame,True)
            if getattr(self, 'v3_plan_authority_enabled', False):
                # Static anatomical limits are valid at any gait phase.
                values['joint_envelope'] = average(envelope_values(rot,self.posture_prior_joints,
                    self.posture_prior_mean,self.posture_prior_precision,
                    self.posture_prior_threshold).mean(-1),frame,True)
        # is unconstrained by this term; the pose targets already supervise it.
        if not getattr(self, 'round9_enabled', False):
            stance=support.reshape(*frame.shape,2,3).amax(-1)
            values['stance_orientation']=average(chord(rot[:,:,[7,8]],gtrot[:,:,[7,8]]),stance*frame[...,None],True)
        result = {name+'_loss':value*getattr(self,name+'_weight') for name,value in values.items()}
        if self.bend_coordination_enabled:
            result['bend_coordination_loss']=bend_coordination_loss(
                self,x,gt,data,native,target_native,t)*self.bend_coordination_weight
        if self.root_plan_enabled and getattr(self, 'round6_revised_enabled', False):
            from mix.motion.gait.palm_supervision import planner_losses
            result.update(planner_losses(self, data, gt, target_native))
        return result

    @torch.no_grad()
    def posture_metrics(self,x,gt,data):
        if not self.posture_enabled:return {}
        if not self.root_plan_enabled:
            frame=data['frame_valid'].to(x)
            envelope=envelope_values(self.rotations(x),self.posture_prior_joints,self.posture_prior_mean,
                                     self.posture_prior_precision,self.posture_prior_threshold)
            return dict(joint_envelope_violation_rate=float(((envelope>0)*frame[...,None]).sum()/(frame.sum()*envelope.shape[-1]).clamp_min(1)))
        from utils.body import native_from_motion
        _,native=native_from_motion(self,gt,vertices=False)
        target=world_points(native,data);frame=data['frame_valid'].to(x)
        if getattr(self, 'round9_enabled', False):
            envelope=envelope_values(self.rotations(x),self.posture_prior_joints,self.posture_prior_mean,
                                     self.posture_prior_precision,self.posture_prior_threshold)
            return dict(plan_root_position_error_m=float(((self.last_motion_plan['position']-target[:,:,0]).norm(dim=-1)*frame).sum()/frame.sum().clamp_min(1)),
                joint_envelope_violation_rate=float(((envelope>0)*frame[...,None]).sum()/(frame.sum()*envelope.shape[-1]).clamp_min(1)))
        labels,valid=support_targets(target[:,:,60:66],frame,self.motion_fps,self.support_height_m,
                                     self.support_speed_mps,data.get('ground_height',self.ground_height))
        plan=self.last_motion_plan
        pred=plan['support_logits'].sigmoid()>.5
        mask=valid[...,None].expand_as(labels)
        envelope=envelope_values(self.rotations(x),self.posture_prior_joints,self.posture_prior_mean,
                                 self.posture_prior_precision,self.posture_prior_threshold)
        return {'plan_root_position_error_m':float(((plan['position']-target[:,:,0]).norm(dim=-1)*frame).sum()/frame.sum().clamp_min(1)),
                'support_accuracy':float(((pred==(labels>.5))*mask).sum()/mask.sum().clamp_min(1)),
                'support_recall':float((pred*labels*mask).sum()/(labels*mask).sum().clamp_min(1)),
                'support_precision':float((pred*labels*mask).sum()/(pred*mask).sum().clamp_min(1)),
                'joint_envelope_violation_rate':float(((envelope>0)*frame[...,None]).sum()/(frame.sum()*envelope.shape[-1]).clamp_min(1))}
