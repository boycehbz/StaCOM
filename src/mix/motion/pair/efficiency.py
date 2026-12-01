from functools import lru_cache

from typing import List, Tuple

import torch

from torch import Tensor

def enabled(model):
    return bool(getattr(model,'redundancy_v25_enabled',True))

@torch.jit.script
def landing_recurrence(initial: Tensor, axes: Tensor, anchors: Tensor,
                       desired: Tensor, budgets: Tensor, sign: Tensor,
                       side: Tensor, active: Tensor) -> Tuple[Tensor,Tensor,Tensor]:
    last_left=torch.zeros_like(initial[:,0]);last_right=torch.zeros_like(last_left)
    seen_left=torch.zeros_like(side[:,0]);seen_right=torch.zeros_like(seen_left)
    starts=torch.jit.annotate(List[Tensor],[])
    offsets=torch.jit.annotate(List[Tensor],[])
    effective=torch.jit.annotate(List[Tensor],[])
    for event in range(side.shape[1]):
        right=side[:,event]
        last=torch.where(right[:,None],last_right,last_left)
        seen=torch.where(right,seen_right,seen_left)
        launch=torch.where(seen[:,None],last,initial[:,event])
        anchor=anchors[:,event];basis=axes[:,event]
        launch_local=torch.einsum('bji,bj->bi',[basis,launch-anchor])[:,0:3:2]
        target=desired[:,event];sgn=sign[:,event];boundary=.06*sgn
        minimum=(.06-sgn*launch_local[:,0]).clamp_min(0)
        budget=torch.maximum(budgets[:,event],minimum+1e-4)
        motion=target-launch_local
        scale=(budget/motion.norm(2,[-1]).clamp_min(1e-6)).clamp(max=1.)
        bounded=launch_local+motion*scale[:,None];outside=sgn*bounded[:,0]<.06
        radius=(budget.square()-(boundary-launch_local[:,0]).square()).clamp_min(1e-10).sqrt()
        z=torch.maximum(torch.minimum(target[:,1],launch_local[:,1]+radius),launch_local[:,1]-radius)
        bounded=torch.stack((torch.where(outside,boundary,bounded[:,0]),torch.where(outside,z,bounded[:,1])),-1)
        starts.append(launch);offsets.append(bounded);effective.append(budget)
        if event+1<side.shape[1]:
            local=torch.stack((bounded[:,0],torch.zeros_like(sgn),bounded[:,1]),-1)
            goal=anchor+(basis@local[:,:,None]).squeeze(-1)
            update_right=right & active[:,event];update_left=(~right) & active[:,event]
            last_right=torch.where(update_right[:,None],goal,last_right)
            last_left=torch.where(update_left[:,None],goal,last_left)
            seen_right=seen_right|update_right;seen_left=seen_left|update_left
    return torch.stack(offsets,1),torch.stack(starts,1),torch.stack(effective,1)

def project(model,table):
    from mix.motion.gait.strict_step_plan import sample
    from mix.motion.gait.trajectory_step_plan import yaw_axes
    base=model.last_motion_plan
    start=sample(base['position'],table['start'])
    start_axes=yaw_axes(sample(base['rotation'],table['start']))
    end_axes=yaw_axes(sample(base['rotation'],table['end']))
    sign=1-2*table['side'].to(start)
    local=torch.stack((.11*sign,torch.zeros_like(sign),torch.zeros_like(sign)),-1)
    initial=start+(start_axes@local[...,None]).squeeze(-1)
    landing,launch,budget=landing_recurrence(initial,end_axes,table['root_anchor'],
        table['landing'],table['stride_budget'],sign,table['side'].bool(),table['active'].bool())
    return dict(table,landing=landing,stride_start=launch,effective_stride_budget=budget)

@lru_cache(maxsize=64)
def temporal_basis(n,stride,device,dtype):
    """Only constants are cached: no motion tensor or autograd graph retained."""
    clock=torch.arange(n,device=device,dtype=dtype)
    nodes=torch.arange(0,n,stride,device=device,dtype=dtype)
    if (n-1)%stride:nodes=torch.cat((nodes,nodes.new_tensor([n-1])))
    weights=(1-(clock[None]-nodes[:,None]).abs()/stride).clamp_min(0)
    weights=weights/weights.sum(-1,keepdim=True)
    right=torch.searchsorted(nodes,clock,right=True).clamp(1,len(nodes)-1)
    left=right-1;h=nodes[right]-nodes[left];u=((clock-nodes[left])/h)[:,None]
    return weights,nodes[1:]-nodes[:-1],left,right,h[:,None],u

def temporal_endpoint(value,valid,stride=4):
    result=[]
    for p in range(len(value)):
        n=int(valid[p].sum())
        if n<2:
            result.append(value[p]);continue
        if not torch.equal(valid[p].bool(),torch.arange(len(valid[p]),device=valid.device)<n):
            raise ValueError('V23 requires contiguous valid frames')
        weights,interval,left,right,h,u=temporal_basis(n,stride,value.device,value.dtype)
        controls=weights@value[p,:n]
        slopes=(controls[1:]-controls[:-1])/interval[:,None]
        tangent=torch.cat((slopes[:1],(slopes[:-1]+slopes[1:])*.5,slopes[-1:]),0)
        smooth=(2*u**3-3*u**2+1)*controls[left]+(u**3-2*u**2+u)*h*tangent[left]
        smooth+=(-2*u**3+3*u**2)*controls[right]+(u**3-u**2)*h*tangent[right]
        result.append(torch.cat((smooth,value[p,n:]),0))
    return torch.stack(result)
