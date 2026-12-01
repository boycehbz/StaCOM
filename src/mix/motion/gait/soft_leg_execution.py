"""Phase-specific soft lift teaching; no foot projection or root shortcut."""
import math
import torch
import torch.nn.functional as F
from mix.motion.gait.walkpredict import mean,robust

WEIGHTS = dict(gt_plan_chain=3.,gt_plan_rotation=3.,gt_plan_direction=.75,
               support_slide=3.,support_anchor=1.5,
               swing_knee_lift=3.,swing_foot_lift=4.,swing_chain_lift=2.,
               swing_knee_flexion=2.)


def enabled(model):
    return getattr(model,'v3_plan_authority_settings',{}).get('soft_leg_execution',False)


def height_plan(plan,teacher):
    """Use the detached GT-adapted clearance for ALL training height losses.

    The planner retains its own supervised prediction. This execution teacher
    uses the same predicted event times; it cannot shrink to match a miss.
    Inference never calls this function or receives GT.
    """
    result=dict(plan)
    swing=plan['state'].detach().argmax(-1)!=0
    height=torch.maximum(plan['height_target'].detach(),teacher['desired_sole'].detach())
    result['height_target']=torch.where(swing,height,torch.zeros_like(height))
    table=dict(plan['book_table']);peaks=table['height'].detach().clone()
    for b in range(len(height)):
        for k in range(int(table['count'][b])):
            p=float(table['peak'][b,k]);side=int(table['side'][b,k])
            if 0<=p<height.shape[1]:
                t=min(height.shape[1]-1,round(p))
                peaks[b,k]=torch.maximum(peaks[b,k],height[b,t,side])
    table['height']=peaks;result['book_table']=table
    return result


def flexion(points,reference):
    upper=F.normalize(points[:,:,[4,5]]-points[:,:,[1,2]],dim=-1)
    lower=F.normalize(points[:,:,[7,8]]-points[:,:,[4,5]],dim=-1)
    a=F.normalize(reference[:,:,[4,5]]-reference[:,:,[1,2]],dim=-1)
    b=F.normalize(reference[:,:,[7,8]]-reference[:,:,[4,5]],dim=-1)
    normal=torch.cross(a,b,dim=-1)
    normal=torch.where(normal.norm(dim=-1,keepdim=True)>1e-5,F.normalize(normal,dim=-1),
                       normal.new_tensor([1.,0.,0.])).detach()
    sine=(torch.cross(upper,lower,dim=-1)*normal).sum(-1)
    return torch.atan2(sine,(upper*lower).sum(-1))


def terms(points,teacher,plan,valid):
    goal=teacher['points'].detach()
    phase=plan['state'].detach().argmax(-1)
    mask=valid[...,None]*teacher['mask'].detach()
    def swing_mean(value):
        # Rise and descent both keep their full weight. Support is excluded.
        costs=[mean(value,mask*(phase==s)) for s in (1,2) if (mask*(phase==s)).any()]
        return torch.stack(costs).mean() if costs else value.sum()*0
    def deficit(p,g):
        short=F.relu(g-p)
        return robust(short,.025)+.25*(short/.05).square()
    knee=swing_mean(deficit(points[:,:,[4,5],1],goal[:,:,[4,5],1]))
    # Ankle, instep, heel, big toe and small toe are equally weighted groups.
    foot=[]
    for ids in ([7,8],[10,11],[62,65],[60,63],[61,64]):
        foot.append(swing_mean(deficit(points[:,:,ids,1],goal[:,:,ids,1])))
    # Sample along the bones so lifting only the toes cannot satisfy the chain.
    chain=[]
    for a,b in (([1,2],[4,5]),([4,5],[7,8]),([7,8],[10,11])):
        for alpha in (.25,.5,.75):
            p=points[:,:,a,1]*(1-alpha)+points[:,:,b,1]*alpha
            g=goal[:,:,a,1]*(1-alpha)+goal[:,:,b,1]*alpha
            chain.append(swing_mean(deficit(p,g)))
    angle=F.relu((flexion(points,goal)-flexion(goal,goal)).abs()-math.radians(2))
    knee_angle=swing_mean(robust(angle,math.radians(10))+.25*(angle/math.radians(15)).square())
    return dict(swing_knee_lift=knee,swing_foot_lift=torch.stack(foot).mean(),
                swing_chain_lift=torch.stack(chain).mean(),swing_knee_flexion=knee_angle)
