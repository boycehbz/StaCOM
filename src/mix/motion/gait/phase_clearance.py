import torch

import torch.nn.functional as F

from mix.motion.gait.walkpredict import robust, mean

def enabled(model):
    return bool(getattr(model,'v3_plan_authority_enabled',False) and
                model.v3_plan_authority_settings.get('clearance_band',False))

def band(plan, allowance=.03):
    target=plan['height_target'].detach()
    # Scale the allowance by event progress: no extra hovering allowance at
    # touchdown. Each predicted event has its own detached peak height.
    table=plan['book_table'];scale=torch.zeros_like(target)
    for b in range(len(target)):
        for k in range(int(table['count'][b])):
            a,z=float(table['start'][b,k]),float(table['end'][b,k]);s=int(table['side'][b,k])
            t=torch.arange(target.shape[1],device=target.device)
            inside=(t>=a)&(t<z)
            scale[b,:,s]=torch.where(inside,target[b,:,s]/table['height'][b,k].detach().clamp_min(.01),scale[b,:,s])
    return target,target+allowance*scale.clamp(0,1)

def cost(sole,plan,allowance=.03,deficit_scale=.02):
    low,high=band(plan,allowance)
    return robust(F.relu(low-sole),deficit_scale)+.25*robust(F.relu(sole-high),.03)

def apex_loss(sole,plan,valid,deficit_scale=.01):
    """Every observable planned step pays its own deficit, never clip-max."""
    values=[];table=plan['book_table']
    for b in range(len(sole)):
        n=int(valid[b].sum())
        for k in range(int(table['count'][b])):
            p=float(table['peak'][b,k]);s=int(table['side'][b,k])
            if 0<=p<n:
                t=max(0,min(n-1,int(round(p))))
                values.append(robust(F.relu(table['height'][b,k].detach()-sole[b,t,s]),deficit_scale))
    return torch.stack(values).mean() if values else sole.sum()*0

def height_direction(sole,plan,valid):
    # Only penalise reversing the planned rise/fall; do not demand the exact
    # derivative of a 4cm curve from an otherwise safe higher stride.
    state=plan['state'].detach().argmax(-1)
    delta=sole[:,1:]-sole[:,:-1]
    pair=valid[:,1:]*valid[:,:-1]
    rising=(state[:,1:]==1)&(state[:,:-1]==1)
    lowering=(state[:,1:]==2)&(state[:,:-1]==2)
    error=F.relu(-delta-.001)*rising+F.relu(delta-.001)*lowering
    return mean(robust(error,.01),(rising|lowering).to(sole)*pair[...,None])
