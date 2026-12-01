"""Optional planner-only gait limits; count is a GT interval, not an exact label.

GT and observed path measurements are detached demands. Geometry losses cannot
be paid by slowing the actor, rotating the root, or modifying body shape.
"""
import math
import torch
import torch.nn.functional as F
from mix.motion.gait import event_book as eb
from mix.motion.gait.trajectory_step_plan import yaw_axes

WEIGHTS = dict(count_range=8., count_stride_budget=2., step_range=3.,
               unnecessary_swing=2., landing_root_lag=3.,bend_quiet_takeoff=8.)


def enabled(model):
    return bool(getattr(model, 'v3_plan_authority_settings', {}).get('strict_step_plan', False))


def count_bounds(count, lower=.75, upper=1.5):
    return (torch.ceil(count*lower).long().clamp(0, eb.MAX_EVENTS),
            torch.floor(count*upper).long().clamp(0, eb.MAX_EVENTS))


def count_interval_loss(logits, count, lower=.75, upper=1.5):
    lo, hi = count_bounds(count, lower, upper)
    ids = torch.arange(logits.shape[-1], device=logits.device)[None]
    legal = (ids >= lo[:, None]) & (ids <= hi[:, None])
    # Log probability of the WHOLE permitted interval. A tiny tail at count=16
    # cannot compensate for most probability being on zero.
    return -(torch.logsumexp(logits.masked_fill(~legal, -torch.inf), -1)
             - torch.logsumexp(logits, -1)).mean()


@torch.no_grad()
def effective_demands(model, target, truth, valid, ground=0.):
    """Ignore in-place bends and tiny foot lifts when demanding walking steps."""
    cfg=model.v3_plan_authority_settings
    if not cfg.get('bend_quiet_plan_enabled',False):
        return target['count'],target['travel']
    from mix.motion.gait.root_landing_plan import stationary_bend_mask,planted_feet_mask
    root=truth[:,:,0].detach();feet=truth[:,:,60:66].detach()
    bend=stationary_bend_mask(root,feet,valid,model.motion_fps,cfg,ground)
    count=target['count'].clone()
    centers=feet.reshape(*valid.shape,2,3,3).mean(-2)
    for b in range(len(count)):
        n=int(valid[b].sum())
        false_steps=0
        for k in range(int(target['count'][b])):
            a=max(0,min(n-1,int(target['start'][b,k])))
            z=max(a,min(n-1,int(target['end'][b,k])))
            side=int((target['first'][b]+k)%2)
            offset=(centers[b,z,side,[0,2]]-centers[b,a,side,[0,2]]).norm()
            if offset<cfg.get('bend_micro_step_m',.06) and bend[b,a:z+1].amax()>.15:
                false_steps+=1
        # The event book assumes alternating feet. Dropping only some events
        # would change every later event's side and corrupt the GT teacher.
        if false_steps==int(target['count'][b]) and false_steps:
            count[b]=0
    travel=torch.where(count==0,torch.zeros_like(target['travel']),target['travel'])
    return count,travel


def sample(value, index):
    """Fractional frame lookup, with timing gradients between adjacent frames."""
    index = index.clamp(0, value.shape[1]-1)
    left = index.floor().long(); right = (left+1).clamp_max(value.shape[1]-1)
    b = torch.arange(len(value), device=value.device)[:, None]
    alpha = (index-left).reshape(*index.shape, *([1]*(value.ndim-2)))
    return value[b,left]*(1-alpha)+value[b,right]*alpha


@torch.no_grad()
def flexible_target(target, predicted_count):
    """Teach a GT-shaped event sequence at the chosen count, without count CE.

    Keep the same locomotion interval and relative swing/support proportions.
    Extra steps share that interval and forward distance, rather than appending
    events off-screen or receiving the old event-index target by mistake.
    """
    # Redistributing events across a whole clip would reintroduce swings inside
    # the GT vertical no-step intervals. Keep the corrected event times intact.
    if target.get('_root_vertical_stance', False) and target['_root_vertical_mask'].any():
        return target
    out = {k: v.clone() if isinstance(v,torch.Tensor) else v for k,v in target.items()}
    for b in range(len(predicted_count)):
        old = int(target['count'][b]); new = int(predicted_count[b])
        if old == new or old == 0:
            continue
        if new == 0:
            for key in ('start','peak','end','height','landing','censored'):
                out[key][b].zero_()
            out['count'][b]=0
            continue
        a = target['start'][b,0]; z = target['end'][b,old-1]
        spans = target['end'][b,:old]-target['start'][b,:old]
        fraction = (spans.sum()/(z-a).clamp_min(1)).clamp(.5,.95)
        duration = (z-a)*fraction/new
        gap = (z-a-duration*new)/max(new-1,1)
        if new == 1: duration=z-a
        rank = torch.linspace(0,old-1,new,device=a.device)
        left=rank.floor().long(); right=(left+1).clamp_max(old-1); alpha=rank-left
        for key in ('start','peak','end','height','landing','censored'):
            out[key][b].zero_()
        for k in range(new):
            aa=a+k*(duration+gap); zz=aa+duration
            l=int(left[k]);r=int(right[k]);f=alpha[k]
            ratio=((target['peak'][b,:old]-target['start'][b,:old])/spans.clamp_min(1))
            peakratio=((1-f)*ratio[l]+f*ratio[r]).clamp(.2,.8)
            out['start'][b,k]=aa;out['end'][b,k]=zz;out['peak'][b,k]=aa+duration*peakratio
            out['height'][b,k]=(1-f)*target['height'][b,l]+f*target['height'][b,r]
            offset=(1-f)*target['landing'][b,l].abs()+f*target['landing'][b,r].abs()
            forward=((1-f)*target['landing'][b,l,1]+f*target['landing'][b,r,1])
            if not target.get('_root_relative_landing',False): forward=forward*old/new
            sign=1-2*int((target['first'][b]+k)%2)
            out['landing'][b,k]=torch.stack((sign*offset[0],forward))
        out['censored'][b,0,0]=target['censored'][b,0,0]
        out['censored'][b,new-1,1]=target['censored'][b,old-1,1]
        out['count'][b]=new
    return out


@torch.no_grad()
def bounds(target, truth, valid):
    """Per-clip GT step sizes, capped by detached anatomical reach."""
    rows=[]
    for b in range(len(valid)):
        n=int(target['count'][b]); active=(1-target['censored'][b,:n,1]).bool()
        values=target['landing'][b,:n][active].abs()
        if not len(values):values=truth.new_tensor([[.20,.25]])
        legs=((truth[b,:,1]-truth[b,:,4]).norm(dim=-1)+(truth[b,:,4]-truth[b,:,7]).norm(dim=-1))
        length=(legs*valid[b]).sum()/valid[b].sum().clamp_min(1)
        normal=torch.quantile(values,.9,dim=0)*1.25
        upper=torch.stack((normal[0].clamp(.20,.45),normal[1].clamp_min(.20).minimum(.85*length)))
        # Root travel per GT step is separate from left-right landing separation.
        advance=(target['travel'][b]/max(n,1)*1.25).clamp(.12,.60)
        rows.append(torch.cat((upper,advance[None])))
    return torch.stack(rows).detach()


def losses(model, plan, target, data, world, truth):
    from mix.motion.gait.plan_step_acceptance import proposals
    plan = proposals(plan)
    valid=data['frame_valid'].to(world); cfg=model.v3_plan_authority_settings
    root_mode=cfg.get('root_anchored_landing',False)
    table=plan['book_table']; limits=bounds(target,truth.detach(),valid)
    probability=plan['book']['count_logits'].softmax(-1)
    effective_count,effective_travel=effective_demands(
        model,target,truth,valid,data.get('ground_height',model.ground_height))
    count_cost=count_interval_loss(plan['book']['count_logits'],effective_count,
        cfg.get('count_lower_ratio',.75),cfg.get('count_upper_ratio',1.5))
    counts=torch.arange(eb.MAX_EVENTS+1,device=world.device,dtype=world.dtype)
    travel=effective_travel.detach().clamp_min(0)
    # Expected COST over count alternatives, not cost of expected count.
    budget=F.relu(travel[:,None]/counts.clamp_min(1)[None]-limits[:,2,None]).square()/.15**2
    budget[:,0]=(travel/.15).square()
    count_stride=(probability*budget).sum(-1).mean()
    mask=table['active'].detach()
    size=F.relu(table['landing'].abs()-limits[:,None,:2]).square().sum(-1)/.10**2
    size=(size*mask).sum()/mask.sum().clamp_min(1)
    # Movement and turning demands cannot be erased by slowing the prediction.
    root=truth[:,:,0].detach(); obj=data['obj_pose'][...,:3,3].detach()
    radius=max(1,round(cfg.get('quiet_window_s',.4)*model.motion_fps/2))
    indices=torch.arange(valid.shape[1],device=world.device)
    n=valid.sum(1).long().clamp_min(1)
    left=(indices-radius).clamp_min(0)[None].expand(len(valid),-1)
    right=torch.minimum((indices+radius)[None],n[:,None]-1)
    batch=torch.arange(len(valid),device=world.device)[:,None]
    def path_distance(p):
        d=(p[:,1:,[0,2]]-p[:,:-1,[0,2]]).norm(dim=-1)*valid[:,1:]*valid[:,:-1]
        cumulative=F.pad(d.cumsum(1),(1,0))
        return cumulative[batch,right]-cumulative[batch,left]
    demand=torch.maximum(path_distance(root),path_distance(obj))
    from utils.rotation_conversions import axis_angle_to_matrix
    pose=data['pose'];aa=pose[:,:,0,:3] if pose.ndim==4 else pose[:,:,:3]
    gtrot=data['motion_frame'][...,:3,:3]@axis_angle_to_matrix(aa.detach())
    forward=yaw_axes(gtrot)[...,:,2]
    a=forward[batch,left];b=forward[batch,right]
    turn=torch.atan2((a[...,2]*b[...,0]-a[...,0]*b[...,2]).abs(),(a*b).sum(-1)).abs()
    quiet=(1-demand/cfg.get('quiet_distance_m',.03)).clamp(0,1)
    quiet*= (1-turn/math.radians(cfg.get('quiet_turn_deg',10.))).clamp(0,1)
    swing=plan['soft_state'][...,1:].sum((-1,-2))
    unnecessary=(swing*quiet*valid).sum()/valid.sum().clamp_min(1)
    # Fractional lookup lets a late landing receive a timing gradient as well
    # as a target-position gradient. Actor and root are fixed observations.
    feet=world.detach()[:,:,[60,61,62,63,64,65]].reshape(*valid.shape,2,3,3).mean(-2)
    launch=sample(feet,table['start']);side=table['side']
    bidx=torch.arange(len(world),device=world.device)[:,None]
    kidx=torch.arange(eb.MAX_EVENTS,device=world.device)[None]
    anchor=launch[bidx,kidx,1-side]
    axes=sample(yaw_axes(model.last_motion_plan['rotation'].detach()),table['start'])
    offset=F.pad(table['landing'][...,:1],(0,2))+F.pad(table['landing'][...,1:],(2,0))
    goal=anchor+(axes@offset[...,None]).squeeze(-1)
    # Use actual generated root, so a correct-looking plan cannot ignore where
    # its body really goes. This loss is not allowed to pull that root backward.
    body=world.detach()[:,:,0];end=sample(body,table['end']);start=sample(body,table['start'])
    direction=(end-start)*world.new_tensor([1.,0.,1.]);length=direction.norm(dim=-1)
    direction=direction/length[...,None].clamp_min(1e-6)
    lag=F.relu(-((goal-end)*direction).sum(-1)-cfg.get('root_lag_allowance_m',.10))
    moving=(length.detach()>.03).to(valid)*mask
    lagcost=((lag/.10).square()*moving).sum()/moving.sum().clamp_min(1)
    if root_mode:
        from mix.motion.gait.root_landing_plan import planner_costs
        revised=planner_costs(model,plan,data,world,truth)
        unnecessary=revised['quiet_takeoff']*cfg.get('root_quiet_gain',6.)
        lagcost=revised['landing_region']
    result=dict(count_range=count_cost,count_stride_budget=count_stride,step_range=size,
                unnecessary_swing=unnecessary,landing_root_lag=lagcost)
    if root_mode and cfg.get('bend_quiet_plan_enabled',False):
        result['bend_quiet_takeoff']=revised['bend_quiet_takeoff']
    return result
