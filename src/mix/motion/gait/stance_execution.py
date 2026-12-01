import torch

import torch.nn.functional as F

from mix.motion.gait.walkpredict import robust

def terms(world,sole,valid,plan,rotation,fps=30.,landing_goals=None,landing_radius=.05):
    from mix.motion.gait.plan_authority import detach_tree,swing_path
    from mix.motion.gait.trajectory_step_plan import yaw_axes
    plan=detach_tree(plan)
    state=plan['state'].argmax(-1)
    markers=world[:,:,[60,61,62,63,64,65]].reshape(*valid.shape,2,3,3)
    feet=markers.mean(-2)
    path,path_mask=swing_path(feet,plan,yaw_axes(rotation.detach()),valid,landing_goals)
    zero=world.sum()*0+sole.sum()*0
    ground=[];speed=[];anchor=[];touchdown=[]
    for b in range(len(valid)):
        n=int(valid[b].sum())
        for s in (0,1):
            support=(state[b,:n,s]==0)&(valid[b,:n]>.5)
            starts=torch.where(support&~F.pad(support[:-1],(1,0),value=False))[0]
            for start in starts.tolist():
                end=start+1
                while end<n and bool(support[end]):end+=1
                m=markers[b,start:end,s]
                a=m[0].detach().clone()
                # Preserve the PLANNED touchdown target into subsequent stance.
                # An incorrect airborne first support pose cannot reset it.
                if landing_goals is not None:
                    from mix.motion.gait.landing_target import event_at_support_start
                    k=event_at_support_start(plan['book_table'],b,s,start,n)
                    if k is not None:
                        goal=landing_goals[b,k]
                        error=(feet[b,start,s].detach()-goal)[[0,2]]
                        delta=error.norm()
                        a[:,[0,2]]+=(goal-feet[b,start,s].detach())[[0,2]]*(1-landing_radius/delta.clamp_min(landing_radius))
                elif start>0 and bool(path_mask[b,start-1,s]):
                    goal=path[b,start-1,s]
                    a[:,[0,2]]+=(goal-feet[b,start,s].detach())[[0,2]]
                ground.append(robust(F.relu(sole[b,start:end,s].abs()-.005),.015).mean())
                drift=(m[...,[0,2]]-a[None,...,[0,2]]).norm(dim=-1)
                anchor.append(robust(F.relu(drift-.005),.02).mean())
                if end-start>1:
                    velocity=(m[1:,...,[0,2]]-m[:-1,...,[0,2]])*fps
                    # Metres/second, per material marker; hovering never bypasses this.
                    speed.append(robust(F.relu(velocity.norm(dim=-1)-.03),.15).mean())
                if start>0 and state[b,start-1,s]!=0:
                    z=min(end,start+3)
                    landing=robust(F.relu(sole[b,start:z,s].abs()-.005),.01).mean()
                    touchdown.append(landing)
    average=lambda xs:torch.stack(xs).mean() if xs else zero
    return dict(actual_landing=average(ground),support_slide=average(speed),
                support_anchor=average(anchor),landing_settle=average(touchdown))
