"""Train the executed event clock, with GT no-step intervals kept intact.

This module is a teacher/loss only. It never edits an inference event table.
"""
import torch
import torch.nn.functional as F


def enabled(model):
    return bool(getattr(model,'joint_sparse_plan_settings',{}).get('root_vertical_actual_timing',False))


@torch.no_grad()
def teacher(plan, target, valid):
    """Fit GT-shaped events at the predicted count inside GT walking regions.

    A region must contain a retained GT event. Invalid/vertical gaps split it.
    Count changes cannot distribute events through a bend or a quiet prefix.
    Extra events beyond capacity have no fabricated targets: state and capacity
    losses penalize them. Cached targets are cloned, never mutated.
    """
    result={k:v.clone() if isinstance(v,torch.Tensor) else v for k,v in target.items()}
    table=plan['book_table'];slots=table['start'].shape[1]
    fit=torch.zeros_like(table['active']);capacity=torch.zeros_like(target['count'])
    regions_record=[]
    for key in ('start','peak','end','height','landing','censored'):result[key].zero_()
    result['count'].zero_()
    for b in range(len(valid)):
        allowed=valid[b].bool() & ~target['_root_vertical_mask'][b].bool()
        changes=F.pad(allowed.to(torch.int8),(1,1)).diff()
        regions=[]
        for a,z in zip(torch.where(changes==1)[0].tolist(),torch.where(changes==-1)[0].tolist()):
            ids=[k for k in range(int(target['count'][b]))
                 if float(target['start'][b,k])>=a and float(target['end'][b,k])<=z]
            if not ids:continue
            lo=max(float(a),float(target['start'][b,ids[0]]))
            hi=min(float(z),float(target['end'][b,ids[-1]]))
            cap=max(0,int((hi-lo+1)//7))
            if cap:regions.append(dict(lo=lo,hi=hi,ids=ids,capacity=cap,assigned=0))
        cap=min(slots,sum(r['capacity'] for r in regions));capacity[b]=cap
        wanted=min(int(table['count'][b]),cap)
        # Deterministic proportional allocation; preserve order, no trainable GT.
        for _ in range(wanted):
            eligible=[r for r in regions if r['assigned']<r['capacity']]
            chosen=max(eligible,key=lambda r:len(r['ids'])/(r['assigned']+1))
            chosen['assigned']+=1
        out=0
        for r in regions:
            n=r['assigned']
            if not n:continue
            ids=r['ids'];span=r['hi']-r['lo']
            gt_durations=target['end'][b,ids]-target['start'][b,ids]
            fraction=float(gt_durations.sum()/max(span,1e-6))
            total_swing=min(max(fraction*span,6*n),span-max(n-1,0))
            duration=total_swing/n
            gap=(span-total_swing)/(n-1) if n>1 else 0.
            # A single event preserves its learned GT duration, not the region.
            if n==1:duration=min(span,max(6.,float(gt_durations.mean())))
            for j in range(n):
                k=ids[min(len(ids)-1,int(j*len(ids)/n))]
                start=r['lo']+j*(duration+gap);end=start+duration
                ratio=float((target['peak'][b,k]-target['start'][b,k])/gt_durations[ids.index(k)].clamp_min(1))
                peak=start+max(3.,min(duration-3.,ratio*duration))
                if n==len(ids):
                    start=float(target['start'][b,k]);end=float(target['end'][b,k]);peak=float(target['peak'][b,k])
                result['start'][b,out]=start;result['end'][b,out]=end
                result['peak'][b,out]=peak
                result['height'][b,out]=target['height'][b,k]
                result['landing'][b,out]=target['landing'][b,k]
                if j==0:result['censored'][b,out,0]=target['censored'][b,ids[0],0]
                if j==n-1:result['censored'][b,out,1]=target['censored'][b,ids[-1],1]
                fit[b,out]=1;out+=1
        result['count'][b]=out
        regions_record.append(regions)
    result['_actual_timing_match']=fit
    result['_actual_timing_capacity']=capacity
    result['_actual_timing_regions']=regions_record
    return result


def timing_loss(plan, target, valid):
    """Large early/late errors get stronger gradients on the REAL schedule."""
    table=plan['book_table'];fit=target['_actual_timing_match']
    denominator=fit.sum().clamp_min(1)
    loss=table['start'].sum()*0
    for key in ('start','peak','end'):
        censor=(target['censored'][...,0] if key=='start' else
                target['censored'][...,1] if key=='end' else torch.zeros_like(fit))
        loss=loss+(.5*((table[key]-target[key])/8.).square()*fit*(1-censor)).sum()/denominator
    duration=table['end']-table['start'];gt_duration=target['end']-target['start']
    loss=loss+(F.smooth_l1_loss(duration/8,gt_duration/8,beta=.5,reduction='none')*fit*(1-target['censored'].amax(-1))).sum()/denominator
    n=valid.sum(-1)[:,None].to(duration)
    active=table['active'].detach()
    loss=loss+((F.relu(-table['start'])+F.relu(table['end']-n))/8*active).sum()/active.sum().clamp_min(1)
    # Too many events for the legal regions cannot escape through unmatched slots.
    logits=plan['book']['count_logits'];ids=torch.arange(logits.shape[-1],device=logits.device)[None]
    legal=ids<=target['_actual_timing_capacity'][:,None]
    loss=loss+(torch.logsumexp(logits,-1)-torch.logsumexp(logits.masked_fill(~legal,-torch.inf),-1)).mean()
    return loss
