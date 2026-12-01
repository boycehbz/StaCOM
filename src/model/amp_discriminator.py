import torch

from model.amp_features import (TemporalAMP,real_features,features,clip_indices,clips)

from model.amp_gait import WalkAMP,MultiScaleDiscriminator,counter_pairs

from utils.body import native_from_motion

from utils.rotation_conversions import axis_angle_to_matrix

def safe_clip_indices(reference,valid,length,count):
    # Shared clip_indices constructs arange(1,T-length+1); negative endpoints
    # are invalid in torch. Tiny recorded boundary windows are legitimate.
    if reference.shape[1]<=length:return []
    return clip_indices(reference,valid,length,count)

class AdaptiveDiscriminator(MultiScaleDiscriminator):
    def forward(self,value):
        if value.shape[1]==12:return self.short(value)
        if value.shape[1]!=self.length:raise ValueError('Unsupported AMP clip length')
        return super().forward(value)

class FullBodyAMP(WalkAMP):
    def __init__(self,config,device,mean,std):
        super().__init__(config,device,mean,std)
        self.discriminator=AdaptiveDiscriminator(mean,std,config.walk_amp_long_frames).to(device)
        self.optimizer=torch.optim.Adam(self.discriminator.parameters(),lr=config.amp_revised_lr,betas=(.5,.999))
        self.last_scope_gradient={}

    def prepare(self,model,x,data):
        # Original WalkAMP limits generated_features gradients to legs. Body
        # mode includes spine/head/arms, with root/shape/fingers still detached.
        scope=x.new_zeros(x.shape[-1]);scope[6:132]=1
        scoped=x.detach()+(x-x.detach())*scope
        native=native_from_motion(model,scoped,vertices=False)[1]
        rotations=model.rotations(scoped)
        fake=features(rotations,native,data,model.motion_fps)
        with torch.no_grad():
            reference=real_features(model,data)
            gtrot=axis_angle_to_matrix(data['pose'].squeeze(2).reshape(*data['frame_valid'].shape,52,3))
            delta=rotations[:,:,0].detach()@gtrot[:,:,0].transpose(-1,-2)
            gt_native=torch.einsum('btij,btnj->btni',delta,data['native_joints']-data['native_joints'][:,:,:1])+native[:,:,:1].detach()
            gtrot[:,:,0]=rotations[:,:,0].detach()
            real=features(gtrot,gt_native,data,model.motion_fps)
        # Short windows use the real 12-frame head, never repeated/padded clips.
        self.length=48 if int(data['frame_valid'].sum(1).max())>=49 else 12
        self.head_weights=x.new_tensor((.15,.25,.60) if self.length==48 else (.25,.75))
        ids=safe_clip_indices(reference,data['frame_valid'],self.length,self.config.amp_revised_clips_per_sequence)
        if ids:
            kind=self.KINDS[int(self.discriminator.updates)%len(self.KINDS)]
            positive,negative=counter_pairs(model,data,ids,self.length,kind)
            self.pending.append((kind,positive,negative))
        return clips(real,ids,self.length),clips(fake,ids,self.length),ids

PROTECTED=('plan_input.','plan_global.','plan_temporal.','plan_head.','plan_project.',
           'partner_plan.','root_context_','root_state_','root_residual_v23.','event_book_head.',
           'event_book_executor.','joint_sparse_spatial.','gait_landing_adjust.')

class GradientBudget:
    def __init__(self,model,ratio):
        self.active=False;self.ratio=ratio;self.handles=[]
        for name,p in model.named_parameters():
            if p.requires_grad and name.startswith(PROTECTED):
                self.handles.append(p.register_hook(lambda g:torch.zeros_like(g) if self.active else g))

    def backward(self,model,base,amp):
        named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
        params=[p for n,p in named]
        if not amp.requires_grad:
            # Real cached boundary windows can be only 6 frames long. Keep
            # all supervised training, but never invent/repeat frames for AMP.
            base.backward()
            norm=torch.stack([p.grad.norm() for p in params if p.grad is not None]).norm()
            return dict(base_gradient=float(norm),amp_gradient=0.,amp_gradient_scale=0.,
                        amp_applied_ratio=0.,amp_protected_gradient_max=0.)
        base.backward(retain_graph=True)
        # autograd.grad avoids modifying already accumulated base/rollout grads.
        base_norm=torch.stack([p.grad.norm() for p in params if p.grad is not None]).norm()
        self.active=True
        try:grads=torch.autograd.grad(amp,params,allow_unused=True)
        finally:self.active=False
        protected=[g.abs().max() for (n,p),g in zip(named,grads) if n.startswith(PROTECTED) and g is not None]
        protected_max=float(torch.stack(protected).max()) if protected else 0.
        if protected_max!=0:raise RuntimeError('AMP leaked into protected planner parameters')
        norms=[g.norm() for g in grads if g is not None]
        amp_norm=torch.stack(norms).norm() if norms else base_norm*0
        scale=(self.ratio*base_norm/amp_norm.clamp_min(1e-12)).clamp(max=1.)
        for p,g in zip(params,grads):
            if g is not None:p.grad=g*scale if p.grad is None else p.grad+g*scale
        return dict(base_gradient=float(base_norm),amp_gradient=float(amp_norm),
                    amp_gradient_scale=float(scale),amp_applied_ratio=float(amp_norm*scale/base_norm.clamp_min(1e-12)),
                    amp_protected_gradient_max=protected_max)
