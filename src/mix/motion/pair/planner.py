"""Double-only planner warm-up: one recorded clock, root-relative landings.

The motion executor is frozen during this stage. No retimed/flexible-count
teacher is called. Human observations are loss targets only. Censored events
use one-sided boundary constraints rather than disappearing from the loss.
"""
import torch
import torch.nn.functional as F
from mix.motion.objectives.feasibility import balanced
from mix.motion.objectives.repair_losses import huber, boundary_mask
from mix.motion.gait import event_book as eb
from mix.motion.gait.locomotion import world_points
from mix.motion.gait.strict_step_plan import sample
from mix.motion.gait.trajectory_step_plan import yaw_axes
from utils.rotation_conversions import axis_angle_to_matrix

ROOT_MODULES = ('plan_input.','plan_global.','plan_temporal.','plan_head.','partner_plan.','root_context_','root_state_')
EVENT_MODULES = ('event_book_head.','joint_sparse_spatial.',
    'event_book_executor.input.','event_book_executor.temporal.','event_book_executor.event_output.')

def configure(model):
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(ROOT_MODULES+EVENT_MODULES))
    return [{'params':[p for n,p in model.named_parameters() if n.startswith(ROOT_MODULES)],'lr':1e-4},
            {'params':[p for n,p in model.named_parameters() if n.startswith(EVENT_MODULES)],'lr':3e-4}]

def boundary_error(predicted, observed, censored, is_end):
    error=predicted-observed
    bounded=F.relu(-error) if is_end else F.relu(error)
    return torch.where(censored.bool(),bounded,error)

def acceptance(before,after):
    b=before['summary'];a=after['summary']
    improved=all(a[k]<b[k] for k in ('count_error','terminal_error_frames','root_plan_mean_m','worst_pair_root_m'))
    regressions=[]
    for old,new in zip(before['actors'],after['actors']):
        if (old['source_id'],old['actor'])!=(new['source_id'],new['actor']):raise ValueError('Actor identity mismatch')
        issues=[]
        if new['root_plan_mean_m']>old['root_plan_mean_m']+.02:issues.append('root_mean_worse_over2cm')
        if new['root_plan_last15_m']>old['root_plan_last15_m']+.03:issues.append('root_tail_worse_over3cm')
        if new['count_error']>old['count_error']+1:issues.append('count_worse_over1')
        if new['terminal_error_frames']>old['terminal_error_frames']+3:issues.append('terminal_worse_over3frames')
        if new.get('one_foot_collapse',False):issues.append('one_foot_collapse')
        if issues:regressions.append(dict(source_id=new['source_id'],actor=new['actor'],issues=issues))
    return dict(passed=improved and not regressions,aggregate_improved=improved,actor_regressions=regressions,
                full_motion_accepted=False)

def losses(model, data):
    from mix.motion.device import targets
    target=targets(data);valid=data['frame_valid'];plan=model.last_gait_plan
    book=plan['book'];root=model.last_motion_plan;world=world_points(data['native_joints'].detach(),data)
    truth=world[:,:,0];ids=torch.arange(eb.MAX_EVENTS,device=valid.device)[None]
    active=(ids<target['count'][:,None]).to(valid)
    # Teacher count determines loss correspondence only. Exported/inference
    # event tables always use the model's own argmax count.
    matched=eb.schedule(book,valid.shape[1],target['count'])
    probability=book['count_logits'].softmax(-1)
    ce=F.cross_entropy(book['count_logits'],target['count'].long(),reduction='none')
    ordinal=F.binary_cross_entropy(matched['active_probability'].clamp(1e-6,1-1e-6),active,reduction='none').mean(-1)
    first=F.cross_entropy(book['first_logits'],target['first'].long(),reduction='none')
    out={'count':(ce+.25*ordinal).mean(),
         'first':(first*(target['count']>0)).sum()/(target['count']>0).sum().clamp_min(1)}
    if 'side_transition' in book:
        from model.planner import chain_nll
        out['side']=chain_nll(book,data['event_target_side'].long(),target['count'].long())
    elif 'event_target_side' in data:
        side_cost=F.cross_entropy(book['side_logits'].transpose(1,2),data['event_target_side'].long(),reduction='none')
        out['side']=balanced(side_cost,active)
    timing=0
    for name,censor in [('start',0),('end',1)]:
        error=boundary_error(matched[name],target[name],target['censored'][...,censor],name=='end')
        timing=timing+balanced(huber(error/8.,1.),active)
    timing=timing+.5*balanced(huber((matched['peak']-target['peak'])/8.,1.),active)
    out['time']=timing
    # Cover censored tails too: a clipped swing was still ongoing at the cut.
    last=(target['count']-1).clamp_min(0);bi=torch.arange(len(valid),device=valid.device)
    error=boundary_error(matched['end'][bi,last],target['end'][bi,last],target['censored'][bi,last,1],True)
    out['terminal']=(huber(error/8.,1.)*(target['count']>0)).sum()/(target['count']>0).sum().clamp_min(1)
    # No opposing timed/re-timed root supervision. Endpoints are emphasised
    # without any extra root/contact attraction or inference translation.
    position=huber((root['position']-truth)/.20,1.).mean(-1)
    out['root']=balanced(position,valid)+.5*balanced(position,boundary_mask(valid))
    pair=valid[:,1:]*valid[:,:-1]
    out['velocity']=.25*balanced(huber(torch.diff(root['position']-truth,dim=1)*model.motion_fps/.5,1.).mean(-1),pair)
    if 'moving_logits' in root:
        speed=torch.diff(truth[...,[0,2]],dim=1).norm(dim=-1)*model.motion_fps
        speed=F.pad(speed,(1,0),mode='replicate')
        speed=F.avg_pool1d(F.pad(speed[:,None],(2,2),mode='replicate'),5,stride=1)[:,0]
        # A soft band avoids treating tiny capture noise as locomotion. This
        # teacher is loss-only; generation gets the predicted movement state.
        moving=((speed-.04)/.12).clamp(0,1)
        ce=F.binary_cross_entropy_with_logits(root['moving_logits'],moving,reduction='none')
        out['movement_state']=.5*(balanced(ce,valid*moving)+balanced(ce,valid*(1-moving)))
        if 'contact_valid' in data:
            release=data['contact_valid'].detach().reshape(*valid.shape,2).to(valid)
            out['contact_state']=.25*balanced(F.binary_cross_entropy_with_logits(
                root['release_logits'],release,reduction='none').mean(-1),valid)
        still=pair*(1-moving[:,1:])*(1-moving[:,:-1])
        residual=torch.diff(root['position']-truth,dim=1)[...,[0,2]]*model.motion_fps
        out['stop_velocity']=.25*balanced(huber(residual/.20,1.).mean(-1),still)
        # Slow drift can evade a one-frame velocity loss. Compare accumulated
        # displacement over quiet half-second intervals using the same GT clock.
        lag=min(15,truth.shape[1]-1)
        quiet=F.avg_pool1d((valid*(1-moving))[:,None],lag+1,stride=1)[:,0]>.95
        displacement=(root['position'][:,lag:]-root['position'][:,:-lag])-(truth[:,lag:]-truth[:,:-lag])
        out['stop_displacement']=.25*balanced(huber(displacement[...,[0,2]]/.10,1.).mean(-1),quiet.to(valid))
    pose=data['pose'];aa=pose[:,:,0,:3] if pose.ndim==4 else pose[:,:,:3]
    rotation=data['motion_frame'][...,:3,:3]@axis_angle_to_matrix(aa.detach())
    out['rotation']=balanced((root['rotation']-rotation).square().sum((-1,-2))/8,valid)
    relative=(root['position'][0::2]-root['position'][1::2])-(truth[0::2]-truth[1::2])
    out['pair']=.25*balanced(huber(relative/.20,1.).mean(-1).repeat_interleave(2,0),valid)
    feet=world[:,:,60:66].reshape(*valid.shape,2,3,3).mean(-2)
    side=data.get('event_target_side',(target['first'][:,None]+ids)%2).long();event_index=ids.expand(len(valid),-1)
    foot=sample(feet,target['end'])[bi[:,None],event_index,side]
    gtroot=sample(truth,target['end']);gtaxes=yaw_axes(sample(rotation,target['end']))
    relative=(gtaxes.transpose(-1,-2)@(foot-gtroot)[...,None]).squeeze(-1)[...,[0,2]]
    spatial=model.joint_sparse_spatial(book['event_features'])
    complete=active*(1-target['censored'][...,1])
    out['landing']=balanced(huber((spatial[...,2:4]-relative)/.10,1.).mean(-1),complete)
    # Couple the same GT touchdown time, root, and foot in one coordinate frame.
    # Exact-clock correspondence is confined to supervision, never inference.
    p_root=sample(root['position'],target['end']);axes=yaw_axes(sample(root['rotation'],target['end']))
    if 'side_transition' in book:
        # Supervise the actual event root anchor consumed by execution. The
        # first two spatial outputs used to change anchors without receiving
        # this touchdown loss, leaving root/foot training disconnected.
        delta=model.joint_sparse_plan_settings['root_adjust_m']*torch.tanh(spatial[...,:2])
        world_delta=torch.stack((delta[...,0],torch.zeros_like(delta[...,0]),delta[...,1]),-1)
        p_root=p_root+(axes@world_delta[...,None]).squeeze(-1)
        out['event_root']=.25*balanced(huber((p_root-gtroot)/.20,1.).mean(-1),complete)
        out['root_correction']=.05*balanced((delta/.20).square().mean(-1),active)
    local=torch.stack((spatial[...,2],torch.zeros_like(spatial[...,2]),spatial[...,3]),-1)
    goal=p_root+(axes@local[...,None]).squeeze(-1)
    out['joint_landing']=.5*balanced(huber((goal-foot)[...,[0,2]]/.20,1.).mean(-1),complete)
    startfoot=sample(feet,target['start'])[bi[:,None],event_index,side]
    distance=(foot-startfoot)[...,[0,2]].norm(dim=-1)
    budget=.05+1.45*spatial[...,4].sigmoid()
    out['stride']=.25*balanced(huber((budget-distance.clamp(.05,1.50))/.15,1.),complete*(1-target['censored'][...,0]))
    height=plan['raw_execution_height']
    out['height']=.25*balanced(huber((height-target['height'].clamp_min(.04))/.04,1.),active)
    return out

@torch.no_grad()
def actor_metrics(model,data,source):
    from mix.motion.device import targets
    target=targets(data);table=model.last_gait_plan['book_table'];root=model.last_motion_plan
    truth=world_points(data['native_joints'],data)[:,:,0];valid=data['frame_valid'];rows=[]
    for p in range(len(valid)):
        n=int(valid[p].sum());count=int(table['count'][p]);g=int(target['count'][p])
        last=float(table['end'][p,count-1]) if count else 0.
        wanted=float(target['end'][p,g-1]) if g else 0.
        censored=bool(target['censored'][p,g-1,1]) if g else False
        error=(root['position'][p,:n]-truth[p,:n]).norm(dim=-1)
        rows.append(dict(source_id=source,actor=p,count=count,gt_count=g,count_error=abs(count-g),
            last_end=last,gt_last_end=wanted,censored=censored,
            terminal_error_frames=max(0.,wanted-last) if censored else abs(last-wanted),
            root_plan_mean_m=float(error.mean()),root_plan_last15_m=float(error[-15:].mean()),
            event_starts=table['start'][p,:count].tolist(),event_ends=table['end'][p,:count].tolist()))
        if 'event_target_side' in data:
            predicted=table['side'][p,:count];observed=data['event_target_side'][p,:g]
            pc=[int((predicted==s).sum()) for s in (0,1)];gc=[int((observed==s).sum()) for s in (0,1)]
            rows[-1].update(predicted_foot_counts=pc,gt_foot_counts=gc,
                one_foot_collapse=bool(min(gc)>0 and min(pc)==0),
                event_sides=predicted.tolist())
            common=min(count,g)
            rows[-1]['side_error']=float((predicted[:common]!=observed[:common]).float().mean()) if common else float(g>0)
            rows[-1]['transition_error']=float(((predicted[1:common]!=predicted[:common-1])!=(observed[1:common]!=observed[:common-1])).float().mean()) if common>1 else 0.
        true_velocity=torch.diff(truth[p,:n,[0,2]],dim=0)*model.motion_fps
        pred_velocity=torch.diff(root['position'][p,:n,[0,2]],dim=0)*model.motion_fps
        stopped=true_velocity.norm(dim=-1)<.08
        rows[-1]['stationary_velocity_error_mps']=float((pred_velocity-true_velocity).norm(dim=-1)[stopped].mean()) if stopped.any() else None
        rows[-1]['root_tail_displacement_error_m']=float(((root['position'][p,n-1]-root['position'][p,max(0,n-30)])-(truth[p,n-1]-truth[p,max(0,n-30)])).norm())
    return rows
