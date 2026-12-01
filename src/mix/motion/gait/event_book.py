"""Opt-in whole-window event book and plan-conditioned foot execution.

Old checkpoints are unchanged. A count and ordered event table own all clocks;
per-frame states/countdowns are projections of that table, never new forecasts.
"""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from mix.motion.gait.global_gait import GlobalGaitEncoder

MAX_EVENTS=16


class EventBookHead(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.input=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,128),nn.SiLU())
        # Keep physical path distances visible beside hundreds of latent features.
        self.metric=nn.Sequential(nn.Linear(26,128),nn.SiLU(),nn.Linear(128,128))
        self.memory=GlobalGaitEncoder(layers=2)
        self.queries=nn.Parameter(torch.randn(MAX_EVENTS,128)*.02)
        layer=nn.TransformerDecoderLayer(128,4,512,dropout=0.,batch_first=True,norm_first=True)
        self.decoder=nn.TransformerDecoder(layer,2,norm=nn.LayerNorm(128))
        self.count=nn.Linear(128,MAX_EVENTS+1)
        self.first=nn.Linear(128,2)
        self.span=nn.Linear(128,2)
        nn.init.zeros_(self.span.weight)
        self.span.bias.data[:]=torch.tensor([-2.,1.])
        self.events=nn.Linear(128,6)  # preceding gap, duration, apex fraction, landing XZ, height hint
        self.feedback=nn.Linear(16,128)
        self.revise=nn.Linear(128,6)
        nn.init.zeros_(self.revise.weight);nn.init.zeros_(self.revise.bias)

    def enable_vertical_planning(self):
        # Opt-in modules: old checkpoints keep exactly their original graph.
        self.vertical_input=nn.Sequential(nn.Linear(13,128),nn.SiLU(),nn.Linear(128,128))
        self.vertical_state=nn.Linear(128,3)  # other, descending, rising
        self.vertical_condition=nn.Linear(3,128,bias=False)
        self.vertical_duration=nn.Linear(128,1)
        nn.init.zeros_(self.vertical_duration.weight)
        nn.init.constant_(self.vertical_duration.bias,math.log(math.expm1(.3)))

    def forward(self,features,metric,valid,vertical=None):
        encoded=self.input(features)+self.metric(metric[...,:26])
        if vertical is not None:
            encoded=encoded+self.vertical_input(vertical)
        memory=self.memory(encoded,valid)
        state_logits=None
        if vertical is not None:
            state_logits=self.vertical_state(memory)
            memory=memory+self.vertical_condition(state_logits.softmax(-1))*valid[...,None]
        pooled=(memory*valid[...,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        q=self.decoder(self.queries[None].expand(len(memory),-1,-1),memory,
                       memory_key_padding_mask=~valid.bool())
        raw=self.events(q)
        observed=self.feedback(metric[...,26:])*valid[...,None]
        feedback=self.decoder(q,memory+observed,memory_key_padding_mask=~valid.bool())
        # Every call revises the same condition-only base, not last call's deadline.
        delta=torch.tanh(self.revise(feedback))*raw.new_tensor([.15,.15,.15,.06,.06,.15])
        result=dict(count_logits=self.count(pooled),first_logits=self.first(pooled),
                    span_raw=self.span(pooled),raw=raw+delta,base_raw=raw,
                    feedback_revision=delta,event_features=q)
        if vertical is not None:
            result.update(vertical_logits=state_logits,
                          independent_duration=6+30*F.softplus(self.vertical_duration(q)[...,0]))
        return result


def schedule(book,frames,count_override=None):
    device=book['raw'].device;raw=book['raw'];b,k,_=raw.shape
    probabilities=book['count_logits'].softmax(-1)
    count=book['count_logits'].argmax(-1) if count_override is None else count_override
    ids=torch.arange(k,device=device)
    active=(ids[None]<count[:,None]).to(raw)
    probability=torch.flip(torch.cumsum(torch.flip(probabilities[:,1:],[-1]),-1),[-1])
    gates=active+probability-probability.detach()
    n=count.to(raw)
    minimum=(n*7-1).clamp_min(0)
    start=-12+torch.sigmoid(book['span_raw'][:,0])*(frames-minimum+6).clamp_min(6)
    available=(frames+10-start-minimum).clamp_min(1)
    span=minimum+torch.sigmoid(book['span_raw'][:,1])*available
    weights=F.softplus(raw[...,:2])+1e-3
    # First gap is represented by start; each later step has >=1 support frame.
    gap_active=active.clone();gap_active[:,0]=0
    free=(span-minimum).clamp_min(0)
    denominator=(weights[...,0]*gap_active+weights[...,1]*active).sum(-1).clamp_min(1e-6)
    gaps=(1+free[:,None]*weights[...,0]/denominator[:,None])*gap_active
    duration=(6+free[:,None]*weights[...,1]/denominator[:,None])*active
    if 'independent_duration' in book:
        # Swing duration has its own prediction. Unused time becomes support
        # gaps or trailing double support, never longer swings when count drops.
        start=-12+torch.sigmoid(book['span_raw'][:,0])*(frames+6)
        duration=book['independent_duration']*active
        minimum=duration.sum(-1)+(n-1).clamp_min(0)
        available=(frames+10-start-minimum).clamp_min(0)
        free=torch.sigmoid(book['span_raw'][:,1])*available
        denominator=(weights[...,0]*gap_active).sum(-1)+1. # trailing support
        gaps=(1+free[:,None]*weights[...,0]/denominator[:,None])*gap_active
        span=minimum+free
    onset=start[:,None]+torch.cumsum(gaps+duration,-1)-duration
    end=onset+duration
    peak=onset+3+torch.sigmoid(raw[...,2])*(duration-6).clamp_min(0)
    first_hard=book['first_logits'].argmax(-1)
    side=(first_hard[:,None]+ids[None])%2
    first=book['first_logits'].softmax(-1)
    softside=torch.stack([first if i%2==0 else first.flip(-1) for i in range(k)],1)
    hard=F.one_hot(side,2).to(raw)
    side_probability=hard+softside-softside.detach()
    return dict(start=onset,peak=peak,end=end,active=active,gates=gates,side=side,
                soft_side=softside,active_probability=probability,
                side_probability=side_probability,count=count,landing=raw[...,3:5],
                height_hint=.02+.18*torch.sigmoid(raw[...,5]),span=span)


def rasterize(table,frames,valid):
    ref=table['start'];t=torch.arange(frames,device=ref.device,dtype=ref.dtype)[None,:,None]
    start=table['start'][:,None];peak=table['peak'][:,None];end=table['end'][:,None]
    active=table['active'][:,None];gates=table['gates'][:,None]
    hard_rise=((t>=start)&(t<peak)).to(ref)*active
    hard_lower=((t>=peak)&(t<end)).to(ref)*active
    soft_rise=(torch.sigmoid((t-start)/1.25)-torch.sigmoid((t-peak)/1.25))*gates
    soft_lower=(torch.sigmoid((t-peak)/1.25)-torch.sigmoid((t-end)/1.25))*gates
    rise=hard_rise+soft_rise-soft_rise.detach()
    lower=hard_lower+soft_lower-soft_lower.detach()
    side=table['side_probability']
    up=torch.einsum('btk,bks->bts',rise,side)
    down=torch.einsum('btk,bks->bts',lower,side)
    states=torch.stack((1-up-down,up,down),-1)*valid[...,None,None]
    soft_up=torch.einsum('btk,bks->bts',soft_rise,side)
    soft_down=torch.einsum('btk,bks->bts',soft_lower,side)
    soft_state=torch.stack(((1-soft_up-soft_down).clamp_min(.001),soft_up.clamp_min(.001),soft_down.clamp_min(.001)),-1)
    soft_state=soft_state/soft_state.sum(-1,keepdim=True)
    event=rise+lower
    # Derived from the fixed absolute end of the active event, not regressed again.
    ttl=torch.einsum('btk,bks->bts',event*(end-t).clamp_min(0)/30,side)
    landing=torch.einsum('btk,bks,bkd->btsd',event,side,table['landing'])
    height=table.get('height',table['height_hint'])
    up_fraction=((t-start)/(peak-start).clamp_min(1)).clamp(0,1)
    down_fraction=((end-t)/(end-peak).clamp_min(1)).clamp(0,1)
    envelope=torch.minimum(up_fraction,down_fraction)
    envelope=envelope.square()*(3-2*envelope)
    desired_height=torch.einsum('btk,bks->bts',event*envelope*height[:,None],side)
    remaining=((t<end).to(ref)*active).sum(-1)*valid
    soft_remaining=(torch.sigmoid((end-t)/1.25)*gates).sum(-1)
    remaining=remaining+soft_remaining-soft_remaining.detach()
    joint=torch.stack((1-up.sum(-1)-down.sum(-1),up[...,0],down[...,0],up[...,1],down[...,1]),-1)
    softjoint=torch.stack(((1-soft_up.sum(-1)-soft_down.sum(-1)).clamp_min(.001),soft_up[...,0],soft_down[...,0],soft_up[...,1],soft_down[...,1]),-1).clamp_min(.001)
    softjoint=softjoint/softjoint.sum(-1,keepdim=True)
    return dict(state=states,soft_state=soft_state,logits=soft_state.clamp_min(1e-6).log(),
                joint_probability=softjoint,joint_logits=softjoint.log(),joint_index=joint.argmax(-1),
                time_to_land=ttl,remaining_steps=remaining,landing_offset=landing,
                height_target=desired_height,event_weights=event,
                event_raw=torch.cat((torch.cat((landing,ttl[...,None]),-1).flatten(-2),remaining[...,None]),-1))


class EventExecutor(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.input=nn.Sequential(nn.LayerNorm(dim+42+15),nn.Linear(dim+42+15,128),nn.SiLU())
        self.temporal=GlobalGaitEncoder(layers=2)
        self.event_output=nn.Linear(128,2)  # apex timing adjustment, whole-foot peak height
        self.leg=nn.Linear(128,48)
        nn.init.zeros_(self.leg.weight);nn.init.zeros_(self.leg.bias)
        self.event_output.bias.data[1]=-1.

    def forward(self,features,metric,table,valid):
        b,t,_=features.shape
        initial=rasterize(table,t,valid)
        descriptors=torch.cat((initial['state'].flatten(-2),initial['time_to_land'],
                               initial['landing_offset'].flatten(-2),initial['remaining_steps'][...,None],
                               initial['height_target']),-1)
        h=self.temporal(self.input(torch.cat((features,metric,descriptors),-1)),valid)
        # Soft event assignment keeps timing gradients alive even for a missed event.
        times=torch.arange(t,device=h.device,dtype=h.dtype)[None,:,None]
        mid=(table['start']+table['end'])[:,None]/2
        width=((table['end']-table['start'])/2).clamp_min(3)[:,None]
        attention=torch.exp(-.5*((times-mid)/width).square())*valid[...,None]
        pooled=torch.einsum('btk,btd->bkd',attention,h)/attention.sum(1).clamp_min(1e-5)[...,None]
        event=self.event_output(pooled)
        executed=dict(table)
        duration=(table['end']-table['start']-6).clamp_min(0)
        ratio=((table['peak']-table['start']-3)/duration.clamp_min(1)).clamp(.01,.99)
        adjusted=(ratio+.15*torch.tanh(event[...,0])).clamp(0,1)
        executed['peak']=table['start']+3+duration*adjusted
        executed['height']=(getattr(self,'height_floor',.015)
                            +getattr(self,'height_range',.20)*torch.sigmoid(event[...,1]))
        plan=rasterize(executed,t,valid)
        plan.update(book_table=executed,base_book_table=table,
                    execution_residual=.15*torch.tanh(self.leg(
                        h.detach() if getattr(self,'separate_residual_features',False) else h)),
                    execution_height=executed['height'])
        return plan


def init(model,config):
    model.event_book_enabled=bool(getattr(config,'event_book_enabled',False))
    if not model.event_book_enabled:return
    model.event_book_head=EventBookHead(model.latent_dim+9)
    model.event_book_executor=EventExecutor(model.latent_dim+9)
    from mix.motion.gait.walkpredict import init as init_walk_predictor
    init_walk_predictor(model,config)
    from mix.motion.gait.joint_sparse_plan import init as init_joint_sparse
    init_joint_sparse(model,config)


def predict(model,features,data,feedback=None):
    from mix.motion.gait.trajectory_step_plan import demand
    valid=data['frame_valid'].to(features)
    request=demand(model,data)
    if feedback is None:feedback=features.new_zeros(*valid.shape,16)
    metric=torch.cat((request,feedback.detach()),-1)
    book=model.event_book_head(features,metric,valid)
    table=schedule(book,features.shape[1])
    plan=model.event_book_executor(features,metric,table,valid)
    plan.update(book=book,trajectory_demand=request,execution_feedback=feedback.detach())
    return plan


def teacher_book(world,sole,rotation,valid,max_events=MAX_EVENTS):
    """One geometric event extraction supplies EVERY temporal target.

    Whole-foot elevation detects events, heel excursion supplements toe pivots.
    Merge same-side fragments into one step, retain partial boundary events,
    and resolve overlapping left/right evidence once, before any consumer.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks
    from mix.motion.gait.trajectory_step_plan import yaw_axes,local_xz
    arrays={k:[] for k in ('count','first','start','peak','end','landing','height','censored','travel')}
    audits=[]
    for b in range(len(world)):
        n=int(valid[b].sum());w=world[b,:n].detach();floor=sole[b,:n].detach().cpu().numpy()
        heel=w[:,[62,65],1].cpu().numpy()
        base=np.quantile(floor,.1,axis=0).clip(-.015,.025)
        h=np.maximum(floor-base,.5*(heel-np.quantile(heel,.1,axis=0)))
        smooth=gaussian_filter1d(h,1.,axis=0)
        candidates=[]
        for side in (0,1):
            peaks,_=find_peaks(smooth[:,side],height=.012,prominence=.008,distance=6)
            if n>3 and smooth[0,side]>.018 and smooth[0,side]>=smooth[1,side]:peaks=np.r_[0,peaks]
            if n>3 and smooth[-1,side]>.018 and smooth[-1,side]>=smooth[-2,side]:peaks=np.r_[peaks,n-1]
            for peak in peaks:
                threshold=max(.006,min(.018,float(smooth[peak,side])*.25))
                a=int(peak);z=int(peak)
                while a>0 and smooth[a-1,side]>threshold:a-=1
                while z<n-1 and smooth[z+1,side]>threshold:z+=1
                if z-a<3:continue
                candidates.append(dict(side=side,a=a,p=int(peak),z=z+1,height=float(smooth[peak,side])))
        candidates.sort(key=lambda e:(e['a'],e['p']))
        combined=[]
        for e in candidates:
            if combined and combined[-1]['side']==e['side']:
                old=combined[-1];old['z']=max(old['z'],e['z'])
                if e['height']>old['height']:old['p']=e['p'];old['height']=e['height']
            else:combined.append(dict(e))
        # Midpoint partition guarantees that a target never orders both feet up.
        for old,e in zip(combined,combined[1:]):
            if old['z']>=e['a']:
                split=int((old['p']+e['p'])//2)
                old['z']=split;e['a']=split+1
        clean=[]
        for e in combined:
            if e['z']-e['a']<6:continue
            e['p']=int(np.clip(e['p'],e['a']+3,e['z']-3))
            if clean and clean[-1]['side']==e['side']:
                old=clean[-1];old['z']=e['z']
                if e['height']>old['height']:old['p']=e['p'];old['height']=e['height']
            else:clean.append(e)
        overflow=len(clean)>max_events;clean=clean[:max_events]
        count=len(clean);first=clean[0]['side'] if count else 0
        starts=np.zeros(max_events,np.float32);peaks=starts.copy();ends=starts.copy()
        heights=starts.copy();offset=np.zeros((max_events,2),np.float32);censored=np.zeros((max_events,2),np.float32)
        axes=yaw_axes(rotation[b,:n].detach())
        feet=w[:,[60,61,62,63,64,65]].reshape(n,2,3,3).mean(-2)
        for k,e in enumerate(clean):
            a,p,z=e['a'],e['p'],e['z'];side=e['side'];end=min(z,n-1)
            starts[k]=a;peaks[k]=p;ends[k]=z;heights[k]=max(.025,e['height'])
            censored[k]=[a==0,z>=n]
            vector=feet[end,side]-feet[a,1-side]
            offset[k]=local_xz(vector,axes[a]).cpu().numpy()
        root_path=(w[1:,0,[0,2]]-w[:-1,0,[0,2]]).norm(dim=-1).sum()
        values=dict(count=count,first=first,start=starts,peak=peaks,end=ends,landing=offset,height=heights,
                    censored=censored,travel=float(root_path))
        for k,v in values.items():arrays[k].append(v)
        audits.append(dict(raw_peaks=len(candidates),merged_events=count,overflow=overflow,frames=n,events=clean))
    result={k:torch.as_tensor(np.asarray(v),device=world.device,dtype=torch.long if k in ('count','first') else world.dtype) for k,v in arrays.items()}
    result['audit']=audits
    return result


def target_table(target):
    ids=torch.arange(MAX_EVENTS,device=target['count'].device)[None]
    active=(ids<target['count'][:,None]).to(target['start'])
    side=(target['first'][:,None]+ids)%2
    return dict(start=target['start'],peak=target['peak'],end=target['end'],active=active,gates=active,
                side=side,side_probability=F.one_hot(side,2).to(active),count=target['count'],
                landing=target['landing'],height_hint=target['height'],height=target['height'])


def supervision(book,execution,target,valid,flexible_count=False,actual_time_target=None):
    """Event and state targets are projections of exactly the same GT book."""
    tt=target_table(target);mask=tt['active'];den=mask.sum().clamp_min(1)
    matched=(execution['book_table'] if actual_time_target is not None
             else schedule(book,valid.shape[1],target['count']))
    robust=lambda a,b,scale:F.smooth_l1_loss(a/scale,b/scale,beta=.5,reduction='none')
    count=F.cross_entropy(book['count_logits'],target['count'])
    moving=(target['count']>0).to(valid)
    first=(F.cross_entropy(book['first_logits'],target['first'],reduction='none')*moving).sum()/moving.sum().clamp_min(1)
    time_target=actual_time_target if actual_time_target is not None else target
    time_mask=time_target.get('_actual_timing_match',mask)
    time_den=time_mask.sum().clamp_min(1)
    times=0
    for key,censor in (('start',time_target['censored'][...,0]),('peak',torch.zeros_like(time_mask)),('end',time_target['censored'][...,1])):
        times=times+(robust(matched[key],time_target[key],8)*(1-censor)*time_mask).sum()/time_den
    landing=(robust(matched['landing'],target['landing'],.15).mean(-1)*mask*(1-target['censored'][...,1])).sum()/den
    teacher=rasterize(target_table(time_target),valid.shape[1],valid)
    # Train event timing even when the discrete count/first-foot choice is wrong.
    # Count has its own CE + ordinal loss; never let an empty raster kill gradients.
    aligned=dict(matched,gates=(matched['active'].detach() if actual_time_target is not None else mask),side_probability=matched['soft_side'])
    actual=rasterize(aligned,valid.shape[1],valid)['soft_state'].clamp_min(1e-5)
    labels=teacher['state'].detach()
    # Equal class weighting; standing clips remain legitimate examples.
    costs=-(actual.log()*labels*valid[...,None,None]).sum((0,1,2))
    counts=(labels*valid[...,None,None]).sum((0,1,2))
    state=(costs/counts.clamp_min(1)).sum()/(counts>0).sum().clamp_min(1)
    height_prediction=execution['height_target']
    if flexible_count:
        # A retimed legal-count teacher must not send exact-count gradients
        # through the raster's straight-through event gates.
        height_prediction=rasterize(dict(aligned,height=execution['execution_height']),
                                    valid.shape[1],valid)['height_target']
    height=(robust(height_prediction,teacher['height_target'],.04)*valid[...,None]).sum()/(2*valid.sum().clamp_min(1))
    probabilities=book['count_logits'].softmax(-1)
    ordinal=F.binary_cross_entropy(matched['active_probability'].clamp(1e-5,1-1e-5),mask)
    # Movement budget uses immutable teacher travel, so stopping root cannot erase it.
    min_steps=(target['count'].to(valid)*.8).ceil()
    enough=torch.arange(MAX_EVENTS+1,device=valid.device)[None]>=min_steps[:,None]
    # Penalize the probability of omitting required events. A tiny probability
    # at count=16 cannot pay for a dominant count=0; no hard-count surrogate.
    enough_probability=(probabilities*enough).sum(-1).clamp_min(1e-6)
    missing=(-enough_probability.log()*(target['travel']>.10)).mean()
    peak_height=(robust(execution['execution_height'],target['height'],.04)*mask).sum()/den
    revision=book['feedback_revision'].square().mean()
    if flexible_count:
        count=ordinal=missing=book['count_logits'].sum()*0
    return dict(book_count=count,book_ordinal=ordinal,book_first=first,book_time=times,book_landing=landing,
                execution_peak_height=peak_height,
                execution_state=state,execution_height=height,unplanned_travel=missing,
                revision_budget=revision)


def physical_loss(model,x,data,target,plan):
    """Actual geometry sends gradients to both heads through the frozen Flow net."""
    from mix.motion.refinement.foot_landing_repair import leg_surface
    from mix.motion.gait.locomotion import world_points
    from mix.motion.gait.pelvis_relative_legs import leg_native
    native,sole=leg_surface(model,x,data)
    world=world_points(native,data)
    truth=world_points(data['native_joints'].detach(),data)
    valid=data['frame_valid'].to(x);table=target_table(target)
    teacher=rasterize(table,valid.shape[1],valid)
    weight=valid[...,None]
    # Predicted requirement remains live; immutable GT envelope prevents easy relabeling.
    desired=teacher['height_target'].detach()
    swing=(teacher['state'][...,0]<.5).to(x)
    pred_swing=1-plan['state'][...,0]
    clearance=(F.smooth_l1_loss(sole/.04,desired/.04,beta=.5,reduction='none')*swing*weight).sum()/(swing*weight).sum().clamp_min(1)
    agreement=(F.smooth_l1_loss(sole/.04,plan['height_target']/.04,beta=.5,reduction='none')*weight).sum()/weight.sum().clamp_min(1)/2
    # Overdue is measured against immutable event end, never reset by predicted phase.
    support=teacher['state'][...,0].detach()
    floating=(F.relu(sole.abs()-.015).square()/.03**2*support*weight).sum()/(support*weight).sum().clamp_min(1)
    feet=world[:,:,[60,61,62,63,64,65]].reshape(*valid.shape,2,3,3).mean(-2)
    gtfeet=truth[:,:,[60,61,62,63,64,65]].reshape(*valid.shape,2,3,3).mean(-2)
    pair=valid[:,1:]*valid[:,:-1];stance=support[:,1:]*support[:,:-1]*pair[...,None]
    displacement=feet[:,1:]-feet[:,:-1]
    slide=(displacement[...,[0,2]].square().sum(-1)/.01**2*stance).sum()/stance.sum().clamp_min(1)
    # Preserve full leg articulation and amplitude; pelvis-centred teacher coordinates.
    ids=[4,5,7,8,10,11,60,61,62,63,64,65]
    local=world[:,:,ids]-world[:,:,:1];gtlocal=truth[:,:,ids]-truth[:,:,:1]
    chain=(F.smooth_l1_loss(local/.08,gtlocal/.08,beta=.5,reduction='none').mean((-1,-2))*valid).sum()/valid.sum().clamp_min(1)
    toe=world[:,:,[60,61,63,64],1].reshape(*valid.shape,2,2)
    heel=world[:,:,[62,65],1]
    pitch=(F.relu(toe-heel[...,None]-.005).square()/.02**2*weight[...,None]).mean()
    # Actual foot placement and the written landing offset must agree; the GT
    # anchor prevents the planner from declaring the current mistake its goal.
    from mix.motion.gait.trajectory_step_plan import yaw_axes,local_xz
    rotation=data['motion_frame'][...,:3,:3]@model.rotations(model._encode_motion(data))[:,:,0].detach()
    axes=yaw_axes(rotation)
    landing_loss=x.sum()*0;landing_terms=0
    for b in range(len(x)):
        for k in range(int(target['count'][b])):
            if target['censored'][b,k,1]:continue
            a=int(target['start'][b,k]);z=min(int(target['end'][b,k]),x.shape[1]-1)
            s=int((target['first'][b]+k)%2)
            actual=local_xz(feet[b,z,s]-feet[b,a,1-s],axes[b,a])
            objective=target['landing'][b,k].detach()
            written=plan['book_table']['landing'][b,k]
            landing_loss=landing_loss+F.smooth_l1_loss(actual/.10,objective/.10,beta=.5)
            landing_loss=landing_loss+.25*F.smooth_l1_loss(actual/.10,written/.10,beta=.5)
            landing_terms+=1
    return dict(physical_clearance=clearance,physical_agreement=agreement,overdue_airborne=floating,
                support_slide=slide,leg_chain=chain,toe_pitch=pitch,
                physical_landing=landing_loss/max(1,landing_terms))


def total_loss(terms):
    weights=dict(book_count=6.,book_ordinal=2.,book_first=2.,book_time=1.,book_landing=1.,execution_state=1.,
                 execution_height=1.,unplanned_travel=1.,revision_budget=.1,
                 physical_clearance=1.,physical_agreement=.25,overdue_airborne=1.,support_slide=.1,
                 leg_chain=1.,toe_pitch=.1)
    return sum(value*weights.get(key,1.) for key,value in terms.items())


def losses(model,x,data,t,target_native):
    if getattr(model,'walkpredict_v3_enabled',False):
        from mix.motion.gait.walkpredict import losses as v3_losses
        return v3_losses(model,x,data,t,target_native)
    from mix.motion.gait.locomotion import world_points
    truth=world_points(target_native.detach(),data)
    axes=data.get('motion_frame',data['obj_pose'])[...,:3,:3]
    rotation=axes@model.rotations(model._encode_motion(data))[:,:,0].detach()
    target=data.get('_event_book_target')
    if target is None:
        target=teacher_book(truth,data['gt_sole_height'],rotation,data['frame_valid'])
    plan=model.last_gait_plan
    terms=supervision(plan['book'],plan,target,data['frame_valid'])
    terms.update(physical_loss(model,x,data,target,plan))
    # Replace the previous gait-label consumers, rather than train two clocks.
    from mix.motion.gait.learned_gait import NAMES
    result={name+'_loss':x.sum()*0 for name in NAMES}
    result['gait_prediction_loss']=total_loss(terms)
    result.update(step_event_prediction_loss=x.sum()*0,step_event_execution_loss=x.sum()*0,
                  step_planner_responsibility_loss=x.sum()*0)
    model.last_event_book_losses={k:float(v.detach()) for k,v in terms.items()}
    return result
