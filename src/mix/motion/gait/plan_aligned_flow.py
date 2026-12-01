import torch

from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS

from mix.motion.gait.walk_revised import HALPE_LEGS

def enabled(model):
    return getattr(model,'v3_plan_authority_settings',{}).get('plan_aligned_flow',False)

def leg_channels(x):
    mask=x.new_zeros(x.shape[-1])
    for j in LEG_ROTATIONS:mask[6*j:6*(j+1)]=1
    for j in HALPE_LEGS:mask[325+3*j:325+3*(j+1)]=1
    return mask

@torch.no_grad()
def target(model,data,plan,x_gt):
    from mix.motion.gait.event_book_cache import KEYS
    from mix.motion.gait.plan_gt_teacher import build
    labels=data.get('_event_book_target')
    if labels is None:labels={k:data['event_target_'+k] for k in KEYS}
    from mix.motion.gait.landing_target import canonical_gt_target
    if getattr(model,'v3_plan_authority_settings',{}).get('unified_landing',False):
        labels = canonical_gt_target(model,labels,data,data['native_joints'])
    teacher=build(model,data,plan,labels,data['frame_valid'])
    motion=teacher['teacher_motion'].clone()
    _,aux=model._decode_smpl(motion)
    motion[...,325:]=aux.flatten(-2)
    mask=leg_channels(motion)
    desired=x_gt.detach()*(1-mask)+motion.detach()*mask
    return desired,teacher

def loss(model,predicted,target,valid):
    mask=leg_channels(predicted)*valid[...,None]
    return ((predicted-target.detach()).square()*mask).sum()/mask.sum().clamp_min(1)
