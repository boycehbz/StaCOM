import numpy as np

import torch

import torch.nn.functional as F

PAIRS=((0,0),(1,0),(2,0),(0,1),(0,2))

def smooth_scores(scores, valid):
    original=scores.shape
    x=scores.reshape(-1,original[-2],5)
    v=valid.reshape(-1,original[-2]).to(x)
    # Do not blend across missing frames or sample boundaries.
    out=x*3;den=v*3
    for lag,weight in ((1,2.),(2,1.)):
        if x.shape[1]<=lag:continue
        pair=v[:,lag:]*v[:,:-lag]
        for k in range(1,lag):pair=pair*v[:,k:x.shape[1]-lag+k]
        out[:,lag:]=out[:,lag:]+x[:,:-lag]*(pair*weight)[...,None]
        out[:,:-lag]=out[:,:-lag]+x[:,lag:]*(pair*weight)[...,None]
        den[:,lag:]=den[:,lag:]+pair*weight;den[:,:-lag]=den[:,:-lag]+pair*weight
    return (out/den.clamp_min(1)[...,None]).reshape(original)

def path_decode(scores,valid,switch_cost=.5):
    """Viterbi legal order; short evidence can be skipped, never forced long.

    States may remain indefinitely. No fixed starting foot or mandatory step.
    Clip boundaries can begin/end midstep; invalid frames split all history.
    """
    shape=scores.shape[:-1];a=scores.detach().float().cpu().numpy().reshape(-1,shape[-1],5)
    m=valid.detach().bool().cpu().numpy().reshape(a.shape[:2]);out=np.zeros(m.shape,np.int64)
    allowed=np.eye(5,dtype=bool)
    for u,v in ((0,1),(1,2),(2,0),(0,3),(3,4),(4,0)):allowed[u,v]=True
    transition=np.where(allowed,-switch_cost,-1e9);np.fill_diagonal(transition,0.)
    for b in range(len(a)):
        starts=np.flatnonzero(m[b]&~np.r_[False,m[b,:-1]])
        ends=np.flatnonzero(m[b]&~np.r_[m[b,1:],False])+1
        for start,end in zip(starts,ends):
            dp=a[b,start].copy();back=[]
            for t in range(start+1,end):
                choices=dp[:,None]+transition
                arg=choices.argmax(0);back.append(arg);dp=choices[arg,np.arange(5)]+a[b,t]
            state=int(dp.argmax());out[b,end-1]=state
            for t in range(end-2,start-1,-1):
                state=int(back[t-start][state]);out[b,t]=state
    return torch.as_tensor(out,device=scores.device).reshape(shape)

def event_decode(scores,valid):
    """Keep predicted side exchanges; remove short events, complete local order.

    Strict global paths can merge separate steps if 'lower' evidence is weak.
    This policy never bridges two predicted swing events or invents a side.
    Events under four frames (0.13s at30fps) fade through support, not forced
    up. Complete interior events have >=2 rise and >=2 lowering frames.
    """
    shape=scores.shape[:-1];a=scores.detach().float().cpu().numpy().reshape(-1,shape[-1],5)
    m=valid.detach().bool().cpu().numpy().reshape(a.shape[:2]);choice=a.argmax(-1)
    out=np.zeros_like(choice)
    for b in range(len(a)):
        side=np.where(np.isin(choice[b],(1,2)),1,np.where(np.isin(choice[b],(3,4)),2,0))*m[b]
        starts=np.r_[0,np.flatnonzero(side[1:]!=side[:-1])+1,len(side)]
        for lo,hi in zip(starts[:-1],starts[1:]):
            which=int(side[lo]);length=hi-lo
            if not which or length<4:continue
            rise,lower=(1,2) if which==1 else (3,4)
            # Permit a clip starting already in descent, or ending in swing.
            if lo==0 and choice[b,lo]==lower:
                out[b,lo:hi]=lower;continue
            end_open=hi==len(side) or not m[b,hi]
            candidates=list(range(2,length-1))
            if end_open:candidates.append(length)
            values=[a[b,lo:lo+k,rise].sum()+a[b,lo+k:hi,lower].sum() for k in candidates]
            split=candidates[int(np.argmax(values))]
            out[b,lo:lo+split]=rise;out[b,lo+split:hi]=lower
    return torch.as_tensor(out,device=scores.device).reshape(shape)

def distribution(logits,valid=None,version=1):
    states=torch.tensor(PAIRS,device=logits.device,dtype=torch.long)
    scores=logits[...,0,states[:,0]]+logits[...,1,states[:,1]]
    if valid is None:valid=torch.ones(scores.shape[:-1],device=scores.device,dtype=scores.dtype)
    filtered=smooth_scores(scores,valid)
    probability=filtered.softmax(-1)
    if version==3:
        from mix.motion.gait.alternating_gait import decode
        chosen=decode(filtered,valid,evidence=scores)
    elif version==2:chosen=event_decode(filtered,valid)
    elif version==1:chosen=path_decode(filtered,valid)
    else:raise ValueError('Unknown gait continuity version')
    encoding=F.one_hot(states,3).to(logits)
    soft=torch.einsum('...k,ksc->...sc',probability,encoding)
    hard=encoding[chosen]
    return dict(state=hard+(soft-soft.detach()),joint_logits=filtered,
                joint_probability=probability,soft_state=soft,joint_index=chosen)

def envelope(phase,valid=None,ramp_frames=4,decay_lowering=False):
    """Continuous takeoff -> clearance -> landing, not an immediate 6cm step.

    Five-point local distance to support creates smoothstep boundaries. For a
    1-frame impulse the amplitude is 0.156, not 1 (0.94cm at a 6cm request).
    Full-length swing retains 6cm; descending returns continuously to zero.
    No minimum-over-window pass flag and no reward for permanent hovering.
    """
    shape=phase.shape;labels=phase.detach().reshape(-1,shape[-2],2)
    mask=torch.ones(labels.shape[:2],device=phase.device,dtype=torch.bool) if valid is None else valid.bool().reshape(labels.shape[:2])
    active=(labels!=0)&mask[...,None]
    index=torch.arange(labels.shape[1],device=phase.device).view(1,-1,1).expand_as(labels)
    previous=torch.where(active,-torch.ones_like(index),index).cummax(1).values
    following=torch.where(active,torch.full_like(index,labels.shape[1]),index).flip(1).cummin(1).values.flip(1)
    age=(index-previous).float()*active;remain=(following-index).float()*active
    up=(age/ramp_frames).clamp(0,1);down=(remain/ramp_frames).clamp(0,1)
    ramp=torch.minimum(up,down);ramp=ramp.square()*(3-2*ramp)
    if not decay_lowering:return ramp.reshape(shape)
    lowering=(labels==2)&active
    prev_lower=torch.where(lowering,-torch.ones_like(index),index).cummax(1).values
    next_lower=torch.where(lowering,torch.full_like(index,labels.shape[1]),index).flip(1).cummin(1).values.flip(1)
    lower_age=index-prev_lower;lower_remaining=next_lower-index
    # Descent must progress throughout its interval, not hover at 6cm until
    # the last four frames. An isolated brief rise cannot grow during descent.
    last_rise=torch.where(labels==1,index,-torch.ones_like(index)).cummax(1).values
    rise_age=torch.gather(age,1,last_rise.clamp_min(0))
    peak=(rise_age/ramp_frames).clamp(0,1);peak=peak.square()*(3-2*peak)
    peak=torch.where((last_rise>=0)&(last_rise>previous),peak,torch.ones_like(peak))
    fraction=lower_remaining.float()/(lower_age+lower_remaining).clamp_min(1)
    decline=fraction.square()*(3-2*fraction)*peak
    ramp=torch.where(lowering,torch.minimum(ramp,decline),ramp)
    return ramp.reshape(shape)

def event_loss(prob,target,valid):
    """Local handoff evidence and run-length statistics from this clip's GT."""
    zero=prob.sum()*0;transition=zero;duration=zero;count=0
    for lag in (1,3,6,12,24):
        if prob.shape[1]<=lag:continue
        mask=valid[:,lag:]*valid[:,:-lag]
        # Match local change strength, not merely aggregate transition totals.
        change=(prob[:,lag:]-prob[:,:-lag]);truth=(target[:,lag:]-target[:,:-lag]).detach()
        transition=transition+((change-truth).square().sum(-1)*mask).sum()/mask.sum().clamp_min(1)
        # A long single-side run differs from repeated complete GT cycles.
        for side in ((1,2),(3,4)):
            a=prob[...,list(side)].sum(-1);b=target[...,list(side)].sum(-1).detach()
            ar=a[:,:-lag]*a[:,lag:]
            br=b[:,:-lag]*b[:,lag:]
            duration=duration+(((ar-br)*mask).sum(1)/mask.sum(1).clamp_min(1)).square().mean()
        count+=1
    return (transition+duration)/max(count,1)

def stance_terms(points,sole,phase,valid,fps=30.):
    """True sole contact + foot surface attitude + horizontal planted motion.

    points: T,2,3,3 toe/smalltoe/heel. No minimum lets a tilted foot hide a
    penetrating corner. Swing receives no stance gradient.
    """
    from mix.motion.gait.learned_gait import robust
    su=(phase.detach()==0).to(points)*valid[:,None]
    ground=robust(F.relu(sole.abs()-.005),.02)*su
    offsets=points.new_tensor((.005,.005,.015))
    h=points[...,1]-offsets
    # Both corners and heel must approach floor while planted, not only min.
    flat=robust(F.relu(h.abs()-.015),.03).mean(-1)*su
    speed=points.sum()*0
    if len(points)>1:
        pair=su[1:]*su[:-1]
        velocity=torch.diff(points,dim=0)[...,[0,2]]*fps
        speed=(robust(velocity,.15).mean((-1,-2))*pair).sum()/pair.sum().clamp_min(1)
    return dict(ground=ground,flat=flat,speed=speed,support=su)
