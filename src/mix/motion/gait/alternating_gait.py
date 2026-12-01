from functools import lru_cache

import numpy as np

import torch

import torch.nn.functional as F

@lru_cache(maxsize=8)
def graph(min_phase_frames=3):
    if min_phase_frames < 2:
        raise ValueError('Each gait phase requires at least two frames')
    n = min_phase_frames
    output = [0,0,0] + [1]*n + [2]*n + [3]*n + [4]*n
    size = len(output)
    transition = np.full((size,size),-np.inf,dtype=np.float32)
    for k in range(3):transition[k,k]=0.
    lr,ll,rr,rl=3,3+n,3+2*n,3+3*n
    for a,b in ((0,lr),(0,rr),(1,rr),(2,lr),(ll+n-1,1),(rl+n-1,2)):
        transition[a,b]=-.5
    for rise,lower in ((lr,ll),(rr,rl)):
        for start in (rise,lower):
            for k in range(n-1):transition[start+k,start+k+1]=0.
            transition[start+n-1,start+n-1]=0.
        transition[rise+n-1,lower]=-.5
    return np.asarray(output),transition,[0,lr,ll,rr,rl],[0,1,2,lr+n-1,ll+n-1,rr+n-1,rl+n-1]

def decode(scores,valid,min_phase_frames=3,evidence=None):
    shape=scores.shape[:-1]
    a=scores.detach().float().cpu().numpy().reshape(-1,shape[-1],5)
    m=valid.detach().bool().cpu().numpy().reshape(a.shape[:2])
    result=np.zeros(m.shape,np.int64)
    output,trans,initial,terminal=graph(min_phase_frames)
    source=scores if evidence is None else evidence
    raw=source.detach().float().cpu().numpy().reshape(a.shape)
    # Never invent an opposite-foot step simply to unlock another same-foot
    # event. A swing needs a continuous run of the head's own side evidence.
    gates=np.zeros((*m.shape,5),dtype=bool);gates[...,0]=True
    for b in range(len(a)):
        for rise,lower in ((1,2),(3,4)):
            live=(np.maximum(raw[b,:,rise],raw[b,:,lower])>raw[b,:,0]) & m[b]
            starts=np.flatnonzero(live&~np.r_[False,live[:-1]])
            ends=np.flatnonzero(live&~np.r_[live[1:],False])+1
            for lo,hi in zip(starts,ends):
                boundary=lo==0 or hi==len(live) or not m[b,lo-1] or not m[b,hi]
                minimum=min_phase_frames if boundary else 2*min_phase_frames
                if hi-lo>=minimum:gates[b,lo:hi,rise]=True;gates[b,lo:hi,lower]=True
    a=np.where(gates,a,-np.inf)
    for b in range(len(a)):
        starts=np.flatnonzero(m[b]&~np.r_[False,m[b,:-1]])
        ends=np.flatnonzero(m[b]&~np.r_[m[b,1:],False])+1
        for lo,hi in zip(starts,ends):
            dp=np.full(len(output),-np.inf,dtype=np.float32)
            dp[initial]=a[b,lo,output[initial]]
            back=[]
            for t in range(lo+1,hi):
                choices=dp[:,None]+trans
                arg=choices.argmax(0);back.append(arg)
                dp=choices[arg,np.arange(len(output))]+a[b,t,output]
            state=terminal[int(np.argmax(dp[terminal]))]
            result[b,hi-1]=output[state]
            for t in range(hi-2,lo-1,-1):
                state=int(back[t-lo][state]);result[b,t]=output[state]
    return torch.as_tensor(result,device=scores.device).reshape(shape)

def raw_penalties(logits,valid,chosen,min_phase_frames=3):
    """Raw probabilities expose short runs even if the decoder removed them.

    No velocity/height penalty: sustained swing and long standing are legal.
    Boundary fragments and invalid gaps are not counted as complete runs.
    """
    pairs=torch.tensor(((0,0),(1,0),(2,0),(0,1),(0,2)),device=logits.device)
    scores=logits[...,0,pairs[:,0]]+logits[...,1,pairs[:,1]]
    p=scores.softmax(-1);mask=valid.to(p);zero=p.sum()*0
    def run_cost(q,minimum):
        value=zero
        for length in range(1,minimum):
            count=q.shape[1]-length-1
            if count<=0:continue
            weight=mask[:,:count]*mask[:,length+1:length+1+count]
            event=(1-q[:,:count])*(1-q[:,length+1:length+1+count])
            for k in range(1,length+1):
                event=event*q[:,k:k+count]
                weight=weight*mask[:,k:k+count]
            value=value+(event*weight).sum()/weight.sum().clamp_min(1)
        return value
    short=zero
    for k in (1,2,3,4):short=short+run_cost(p[...,k],min_phase_frames)
    for side in ((1,2),(3,4)):
        short=short+run_cost(p[...,list(side)].sum(-1),2*min_phase_frames)
    consistency=(F.cross_entropy(scores.flatten(0,1),chosen.detach().flatten(),reduction='none').reshape_as(mask)*mask).sum()/mask.sum().clamp_min(1)
    return dict(short_state=short,path_consistency=consistency)
