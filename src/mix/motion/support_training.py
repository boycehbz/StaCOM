import torch

from torch.nn import functional as F

from mix.motion.objectives.raw_constraints import robust, reduce_channels

from mix.motion.gait.locomotion import world_points

EXTRA = ('v3_stance_anchor_loss','v3_swing_clearance_loss','v3_touchdown_loss')

@torch.no_grad()
def targets(data):
    valid=data['frame_valid'];stance=data['v2_teacher_stance']
    world=world_points(data['native_joints'],data)
    foot=world[:,:, [7,8]][...,[0,2]]
    previous=F.pad(stance[:,:-1],(0,0,1,0))
    start=(stance>.5)&(previous<.5)
    clock=torch.arange(valid.shape[1],device=valid.device)[None,:,None]
    ids=torch.where(start,clock,-1).cummax(1).values.clamp_min(0)
    anchor=torch.gather(foot,1,ids[...,None].expand_as(foot))
    # Recorded support contradictions are not a reason to distort the body.
    # Disable extra anchor pressure over the entire contradictory segment.
    gt_drift=(foot-anchor).norm(dim=-1)*stance
    drift=torch.zeros_like(gt_drift).scatter_reduce_(1,ids,gt_drift,reduce='amax',include_self=True)
    feasible=torch.gather(drift,1,ids)<=.35
    support=stance*feasible
    start=data['event_target_start'];end=data['event_target_end']
    side=data['event_target_side'].long();count=data['event_target_count']
    active=torch.arange(start.shape[-1],device=valid.device)[None]<count[:,None]
    duration=(end-start).clamp_min(1)
    complete=active&(start>=0)&(end<valid.sum(1,keepdim=True))&(duration>=3)
    if 'event_target_censored' in data:
        complete &= ~data['event_target_censored'].bool().any(-1)
    b=torch.arange(len(valid),device=valid.device)[:,None]
    a=foot[b,start.long().clamp(0,valid.shape[1]-1),side]
    z=foot[b,end.long().clamp(0,valid.shape[1]-1),side]
    complete &= (z-a).norm(dim=-1)>=.05
    phase=((clock-start[:,None])/duration[:,None]).clamp(0,1)
    inside=(clock>start[:,None])&(clock<end[:,None])&complete[:,None]
    arc=.04*torch.sin(torch.pi*phase).square()*inside
    minimum=torch.stack([(arc*(side[:,None]==h)).amax(-1) for h in (0,1)],-1)
    height=torch.maximum(data['gt_sole_height'],minimum)
    touchdown=torch.stack([((clock-end[:,None]).abs()<=.5).logical_and(
        complete[:,None]&(side[:,None]==h)).any(-1) for h in (0,1)],-1).to(valid)*valid[...,None]
    return dict(anchor=anchor,support=support,height=height,touchdown=touchdown,
        root_relative=foot-world[:,:,0,None,[0,2]])

def support_losses(state,data):
    target=targets(data);valid=data['frame_valid'];stance=data['v2_teacher_stance']
    foot=state['world'][:,:, [7,8]][...,[0,2]]
    error=(foot-target['anchor']).norm(dim=-1)
    anchor=2*reduce_channels(robust(error/.10)+robust(F.relu(error-.20)/.05),target['support'])
    swing=2*reduce_channels(robust((state['sole']-target['height'])/.03),valid[...,None]-stance)
    relative=foot-state['world'][:,:,0,None,[0,2]]
    landing=2*reduce_channels(robust((relative-target['root_relative']).norm(dim=-1)/.10)
        +robust((state['sole']-.002)/.02),target['touchdown'])
    return dict(v3_stance_anchor_loss=anchor,v3_swing_clearance_loss=swing,v3_touchdown_loss=landing)
