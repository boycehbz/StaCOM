"""Original-clock event supervision and joint root/landing feasibility.

Only loss targets use recorded humans. Test-time inputs remain object + Pred.
No stronger root-reach weight, no root translation preprocessing.
"""
import torch
import torch.nn.functional as F
from mix.motion.gait import event_book as eb
from mix.motion.gait.strict_step_plan import sample
from mix.motion.gait.trajectory_step_plan import yaw_axes
from mix.motion.gait.locomotion import world_points
from mix.motion.objectives.feasibility import balanced
from mix.motion.objectives.repair_losses import huber


def planning(book, valid, target):
    """Count, original last touchdown, and remaining events have real gradients.

    Teacher-forced count is confined to the timing loss, never generation.
    Censored touchdowns do not become false end-of-window landing targets.
    """
    count=target['count'].long();ids=torch.arange(eb.MAX_EVENTS,device=valid.device)[None]
    active=(ids<count[:,None]).to(valid)
    table=eb.schedule(book,valid.shape[1],count)
    probabilities=book['count_logits'].softmax(-1)
    expected=(probabilities*torch.arange(eb.MAX_EVENTS+1,device=valid.device)).sum(-1)
    count_cost=F.cross_entropy(book['count_logits'],count,reduction='none')+.25*(expected-count).abs()
    uncensored=active*(1-target['censored'][...,1])
    # Last actual complete event per actor, rather than the final padded slot.
    last=torch.where(uncensored>.5,ids,-1).amax(-1)
    bi=torch.arange(len(valid),device=valid.device);ix=last.clamp_min(0)
    end_cost=huber((table['end'][bi,ix]-target['end'][bi,ix])/8.,1.)
    end_cost=end_cost*(last>=0)
    time=0
    for key,c in [('start',0),('end',1)]:
        keep=active*(1-target['censored'][...,c])
        time+=((huber((table[key]-target[key])/8.,1.)*keep).sum(-1)/keep.sum(-1).clamp_min(1))
    # Smooth unfinished-step count curve preserves late demand independently
    # of the flexible-count / retimed execution teacher used by the legacy path.
    clock=torch.arange(valid.shape[1],device=valid.device,dtype=valid.dtype)[None,:,None]
    ap=probabilities[:,1:].flip(-1).cumsum(-1).flip(-1)
    remaining=(torch.sigmoid((table['end'][:,None]-clock)/3)*ap[:,None]).sum(-1)
    truth=(torch.sigmoid((target['end'][:,None]-clock)/3)*active[:,None]).sum(-1)
    tail=(clock[...,0]>=valid.sum(1)[:,None]*2/3).to(valid)*valid
    curve=balanced(huber((remaining-truth)/2,1.),tail)
    return dict(count=count_cost.mean(),timing=time.mean()+end_cost.sum()/(last>=0).sum().clamp_min(1),remaining=curve)


def losses(model,motion,native,data):
    target={k:data['event_target_'+k].detach() for k in ('count','first','start','peak','end','landing','height','censored','travel')}
    valid=data['frame_valid'].to(native);gait=model.last_gait_plan;rootplan=model.last_motion_plan
    out=planning(gait['book'],valid,target)
    world=world_points(native,data);truth=world_points(data['native_joints'].detach(),data)
    table=gait['book_table'];bi=torch.arange(len(valid),device=valid.device)[:,None]
    ki=torch.arange(eb.MAX_EVENTS,device=valid.device)[None]
    keep=(ki<target['count'][:,None]).to(valid)*(1-target['censored'][...,1])
    side=(target['first'][:,None].long()+ki)%2
    feet=world[:,:,60:66].reshape(*valid.shape,2,3,3).mean(-2)
    gtfeet=truth[:,:,60:66].reshape(*valid.shape,2,3,3).mean(-2)
    gtroot=sample(truth[:,:,0],target['end'])
    gtfoot=sample(gtfeet,target['end'])[bi,ki,side]
    # Predicted event end, root anchor, and landing offset stay coupled.
    # Targets are root-relative, preserving a movable feasible body workspace.
    gtrot=data['motion_frame'][...,:3,:3]@model.rotations(model._encode_motion(data)).detach()[:,:,0]
    gtaxes=yaw_axes(sample(gtrot,target['end']))
    desired=(gtaxes.transpose(-1,-2)@(gtfoot-gtroot)[...,None]).squeeze(-1)[...,[0,2]]
    # Compare only like-foot event slots; first-foot CE prevents identity evasion.
    out['first']=F.cross_entropy(gait['book']['first_logits'],target['first'].long(),reduction='none')
    out['first']=(out['first']*(target['count']>0)).sum()/(target['count']>0).sum().clamp_min(1)
    raw=model.joint_sparse_spatial(gait['book']['event_features'])
    out['relative_landing']=balanced(huber((raw[...,2:4]-desired)/.10,1.).mean(-1),keep)
    predicted_side=table['side'];predicted_end=table['end']
    ankle_at_end=sample(feet,predicted_end)[bi,ki,predicted_side]
    axes=yaw_axes(sample(rootplan['rotation'],predicted_end))
    offset=torch.stack((table['landing'][...,0],torch.zeros_like(table['landing'][...,0]),table['landing'][...,1]),-1)
    planned_foot=table.get('root_anchor',sample(rootplan['position'],predicted_end))+(axes@offset[...,None]).squeeze(-1)
    same_foot=(predicted_side==side).to(valid)
    out['touchdown']=balanced(huber((ankle_at_end-planned_foot)[...,[0,2]]/.10,1.).mean(-1),keep*same_foot)
    # Same-frame anatomy, particularly late stance: both root and feet receive
    # gradients. No independent root pull can silently leave feet behind.
    actual=feet-world[:,:,:1];reference=gtfeet-truth[:,:,:1]
    actual_local=(yaw_axes(rootplan['rotation']).transpose(-1,-2)[:,:,None]@actual[...,None]).squeeze(-1)
    gt_local=(yaw_axes(gtrot).transpose(-1,-2)[:,:,None]@reference[...,None]).squeeze(-1)
    clock=torch.arange(valid.shape[1],device=valid.device)[None]
    tail=(clock>=valid.sum(1)[:,None]*2/3).to(valid)*valid
    stance=(gait['state'].detach().argmax(-1)==0).to(valid)
    # Enforce the plausible offset envelope rather than exact mismatched phases.
    excess=F.relu((actual_local[..., [0,2]]-gt_local[..., [0,2]]).norm(dim=-1)-.12)
    out['root_foot']=balanced(huber(excess/.10,1.),valid[...,None])+.5*balanced(huber(excess/.10,1.),tail[...,None]*stance)
    # Temporal envelope uses recorded acceleration magnitude, not a warped
    # demonstration whose event seam can explicitly teach a discontinuity.
    rel=world[:,:,1:22]-world[:,:,:1];gt=truth[:,:,1:22]-truth[:,:,:1]
    acc=torch.diff(rel,n=2,dim=1)*model.motion_fps**2
    gtacc=torch.diff(gt,n=2,dim=1)*model.motion_fps**2
    bound=gtacc.norm(dim=-1).detach()+3.
    excess_acc=F.relu(acc.norm(dim=-1)-bound)
    triple=valid[:,2:]*valid[:,1:-1]*valid[:,:-2]
    out['acceleration']=balanced(huber(excess_acc/5.,1.).mean(-1),triple)
    return {'v6_'+k+'_loss':v*model.double_v6_weights[k] for k,v in out.items()}
