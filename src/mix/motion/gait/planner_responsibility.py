import numpy as np

import torch

import torch.nn.functional as F

def evidence(world, sole, truth, gt_sole, labels, valid, fps):
    """Actual contact resets clocks, not command switches. Standing is legal."""
    from mix.motion.gait.toe_heel_integrated import segments
    from mix.motion.gait.trajectory_step_plan import events
    to_np=lambda x:x.detach().float().cpu().numpy()
    w,gt,h,gh,lab=map(to_np,(world,truth,sole,gt_sole,labels))
    feet=w[:,:,60:66].reshape(*w.shape[:2],2,3,3).mean(-2)
    gf=gt[:,:,60:66].reshape(*gt.shape[:2],2,3,3).mean(-2)
    excess=np.zeros((*valid.shape,2),np.float32)
    hover=np.zeros_like(excess);stalled=np.zeros_like(excess)
    ages=np.zeros_like(excess);confirmed=np.zeros_like(excess)
    gt_events=events(labels,valid);meta=[]
    for b,a,z in segments(valid):
        n=z-a
        if n<3:continue
        p=feet[b,a:z];q=gf[b,a:z];height=h[b,a:z]
        vel=np.zeros_like(p);vel[1:]=np.diff(p,axis=0)*fps;vel[0]=vel[1]
        gvel=np.zeros_like(q);gvel[1:]=np.diff(q,axis=0)*fps;gvel[0]=gvel[1]
        durations=[(end-start)/fps for bb,start,end,s in gt_events if bb==b and a<=start<end<z]
        duration=float(np.quantile(durations,.75)) if durations else None
        steps=[np.linalg.norm(gt[b,end,0,[0,2]]-gt[b,start,0,[0,2]]) for bb,start,end,s in gt_events if bb==b and a<=start<end<z]
        stride=max(float(np.quantile(steps,.75)),.08) if steps else None
        gt_path=np.r_[0,np.linalg.norm(np.diff(gt[b,a:z,0],axis=0)[:,[0,2]],axis=-1).cumsum()]
        root_path=np.r_[0,np.linalg.norm(np.diff(w[b,a:z,0],axis=0)[:,[0,2]],axis=-1).cumsum()]
        body_speed=max(gt_path[-1],root_path[-1])/max((n-1)/fps,1/fps)
        moving=bool(gt_path[-1]>.10 and body_speed>.05)
        contact=np.zeros((n,2),bool)
        for side in (0,1):
            teach=lab[b,a:z,side]==0
            gs=np.linalg.norm(gvel[..., [0,2]],axis=-1)[:,side]
            limit=max(.15,float(np.quantile(gs[teach],.8))+.05) if teach.any() else .15
            contact[:,side]=(abs(height[:,side])<=.025)&(abs(vel[:,side,1])<=.25)&(np.linalg.norm(vel[:,side][:,[0,2]],axis=-1)<=limit)
            contact[1:,side]&=contact[:-1,side].copy();contact[0,side]=False
            air_start=None
            for t in range(n):
                if contact[t,side]:air_start=None
                elif height[t,side]>.03 and air_start is None:air_start=t
                if air_start is None:continue
                age=(t-air_start)/fps;ages[b,a+t,side]=age
                if duration is not None:hover[b,a+t,side]=max(0.,age/(duration+2/fps)-1.)
            confirmed[b,a:z,side]=contact[:,side]
        last_exchange=0;last_side=None;was_air=np.zeros(2,bool);last_contact=np.zeros(2,bool)
        for t in range(n):
            was_air|=height[t]>.03
            for side in (0,1):
                if contact[t,side] and not last_contact[side] and was_air[side]:
                    if last_side is None or side!=last_side:last_exchange=t;last_side=side
                    was_air[side]=False
            if moving and stride is not None:
                travel=max(root_path[t]-root_path[last_exchange],gt_path[t]-gt_path[last_exchange])
                slide=np.linalg.norm((p[t]-p[last_exchange])[:,[0,2]],axis=-1)
                overdue=max(0.,travel/(stride+.05)-1.)
                stalled[b,a+t]=overdue*np.clip(slide/.10,0,2)
            last_contact=contact[t].copy()
        excess[b,a:z]=np.minimum(hover[b,a:z]+stalled[b,a:z],4.)
        meta.append(dict(batch=int(b),start=int(a),end=int(z),moving=moving,GT_duration_s=duration,GT_stride_m=stride,
                         max_hover_excess=float(hover[b,a:z].max()),max_stall_excess=float(stalled[b,a:z].max())))
    tensor=lambda x:torch.as_tensor(x,device=world.device,dtype=world.dtype)
    return dict(weight=tensor(excess),hover=tensor(hover),stall=tensor(stalled),age=tensor(ages),
                grounded=tensor(confirmed),segments=meta)

def objective(plan, labels, target, observed, valid):
    """Fixed GT answers prevent all-support, fake landing or rapid-flip escape."""
    from mix.motion.gait.trajectory_step_plan import robust,mean
    weight=observed['weight'].detach()*valid[...,None]
    ce=F.cross_entropy(plan['logits'].flatten(0,2),labels.flatten(),reduction='none').reshape_as(weight)
    classification=(ce*weight).sum()/(2*valid.sum().clamp_min(1))
    event_weight=weight*target['mask']
    mask=valid[...,None].expand_as(weight)
    timing=mean(robust(plan['time_to_land']-target['time'],.25)*event_weight,mask)
    landing=mean(robust(plan['landing_offset']-target['offset'],.08).mean(-1)*event_weight,mask)
    missed=(labels==0).to(weight)*weight
    deadline=mean(robust(F.relu(plan['time_to_land']-1/30),.25)*missed,mask)
    return classification+.25*timing+.1*landing+.1*deadline

def loss(model, data, world, truth, sole, labels, target, valid):
    if 'gt_sole_height' not in data:raise ValueError('Planner responsibility requires cached GT sole heights')
    observed=evidence(world,sole,truth,data['gt_sole_height'],labels,valid,model.motion_fps)
    features,metric=model._planner_responsibility_inputs
    head=model.trajectory_step_head
    event=head(features,metric,valid)
    plan=model.learned_gait_head(features+head.condition(metric)+head.event_condition(event['event_raw']),valid)
    plan.update(event)
    cost=objective(plan,labels,target,observed,valid)
    model.last_planner_responsibility_diagnostics=dict(
        loss=float(cost.detach()),risk_fraction=float((observed['weight']>0).float().mean()),
        mean_risk=float(observed['weight'].mean()),max_air_age_s=float(observed['age'].max()),
        evidence_detached=True,scope='gait/event heads only',segments=observed['segments'])
    return cost
