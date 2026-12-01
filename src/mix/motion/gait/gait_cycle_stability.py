"""Actual foot completion/alternation and trajectory stability, opt-in.

The head cannot satisfy these losses by reporting a state: physical toe/heel
positions supply the signal. Static ground contact is legal for any duration.
"""
import torch
import torch.nn.functional as F
from mix.motion.gait import learned_gait as g
from mix.motion.gait.root_step_stance import points,intervals
from mix.motion.gait.root_foot_pacing import rotation_jitter,ROTATION_IDS


def baseline(teacher=None,like=None):
    if teacher is not None:return g.marker_baseline(teacher)[:,:3]
    return like.new_tensor([[0.,0.,.015],[0.,0.,.015]])


def prolonged_hover(height,base,fps=30.,max_seconds=1.2):
    """Only the overdue tail of each physical airborne interval is lowered.

    Max(toe,smalltoe,heel) detects a heel that remains suspended over a planted
    toe. Fresh takeoff is free. It never imposes a maximum standing duration.
    """
    residual=height[:,:,:3]-base[None]
    airborne=(residual.detach().amax(-1)>.035)
    mask=torch.zeros_like(residual[...,0]);limit=max(1,round(fps*max_seconds))
    for side in (0,1):
        for a,z in intervals(airborne[:,side]):
            if z-a+1<=limit:continue
            mask[a+limit:z+1,side]=1
    cost=g.robust(F.relu(residual-.02),.025).mean(-1)
    return (cost*mask).sum()/mask.sum().clamp_min(1),mask


def contact_states(height,base):
    # A toe pivot alone is neither complete grounding nor complete lift.
    h=height[:,:,:3]-base[None]
    h=g.smooth(h)
    grounded=torch.sigmoid((.025-h.amax(-1))/.012)
    airborne=torch.sigmoid((h.amin(-1)-.025)/.012)
    return grounded,airborne


def alternation(height,teacher,base):
    """Physical bilateral exchange statistics at several time scales.

    Compare per-side active proportions and cross-side transfers with this
    clip's teacher, without prescribing the frame of a particular step.
    Both-air and same-leg-only motion cannot replace left/right transfer.
    """
    ground,air=contact_states(height,base)
    gt_ground,gt_air=contact_states(teacher.detach(),base)
    def support_exchange(s,a):return torch.stack((a[:,0]*s[:,1],a[:,1]*s[:,0]),-1)
    actual=support_exchange(ground,air);desired=support_exchange(gt_ground,gt_air).detach()
    marginal=g.robust(F.relu((actual.mean(0)-desired.mean(0)).abs()-.06),.15).mean()
    changes=height.sum()*0;count=0
    for lag in (3,6,12,18):
        if len(height)<=lag:continue
        # Opposite-side handoff, not just repeated up/down on the same side.
        a=(actual[:-lag]*actual[lag:].flip(-1)).sum(0)
        b=(desired[:-lag]*desired[lag:].flip(-1)).sum(0)
        changes=changes+g.robust(F.relu(.75*b-a),1.).mean()+.25*g.robust(F.relu(a-1.5*b-1),1.).mean();count+=1
    return marginal+changes/max(count,1)


def joint_jerk(world,teacher=None):
    p=points(world)
    if len(p)<4:return p.sum()*0
    # Third differences punish rapid bending of a swing curve, not constant
    # forward velocity. GT tolerance allows natural takeoff/landing impulses.
    d=torch.diff(p,n=3,dim=0)
    tol=p.new_tensor(.0015)
    if teacher is not None:
        tol=torch.quantile(torch.diff(points(teacher.detach()),n=3,dim=0).abs(),.95,dim=0).clamp_min(.0015)
    return g.robust(F.relu(d.abs()-tol),.005).mean()


def training_terms(world,truth,floor,fps,max_seconds):
    h=points(world)[...,1]-floor;gh=points(truth.detach())[...,1]-floor;b=baseline(gh)
    # Do not let one anomalously long teacher interval disable the loss for
    # the entire clip. This is a soft airborne-duration ceiling, not a clock
    # for when to initiate a step; standing never activates it.
    hover,mask=prolonged_hover(h,b,fps,max_seconds)
    return dict(hover=hover,alternation=alternation(h,gh,b),jerk=joint_jerk(world,truth),overdue=mask)


def smooth_array(value,window=9,endpoint=False):
    """Cubic Savitzky-Golay projection: preserve smooth stride-scale motion."""
    from scipy.signal import savgol_filter
    n=len(value);window=min(window,n if n%2 else n-1)
    if window<5:return value.clone()
    smooth=torch.as_tensor(savgol_filter(value.detach().cpu().numpy(),window,3,axis=0,mode='interp').copy(),device=value.device,dtype=value.dtype)
    if endpoint:
        t=torch.linspace(0,1,n,device=value.device,dtype=value.dtype).reshape((n,)+(1,)*(value.ndim-1))
        smooth=smooth+(1-t)*(value[0]-smooth[0])+t*(value[-1]-smooth[-1])
    return smooth


@torch.no_grad()
def pre_refine(model,x,data):
    """Explicit inference stabilizer before existing collision/contact repair.

    No invented step or height trajectory. Preserve root endpoints, cap root
    positional change at 3cm, leave shape/hands unchanged. Log the intervention
    separately; its improvement is not evidence that training learned it.
    """
    from mix.motion.gait.toe_heel_integrated import segments
    from utils.rotation_conversions import matrix_to_rotation_6d
    result=x.detach().clone();rot=model.rotations(x);root_start=model.pose_dim+model.shape_dim
    max_shift=0.
    for b,a,z in segments(data['frame_valid']):
        q=rot[b,a:z,list(ROTATION_IDS)]
        target=smooth_array(q,model.learned_gait_settings.stability_window,endpoint=True)
        u,_,v=torch.linalg.svd(target);sign=torch.linalg.det(u@v)
        diag=torch.ones_like(sign)[...,None].expand(*sign.shape,3).clone();diag[...,-1]=sign
        projected=(u*diag[...,None,:])@v
        six=result[b,a:z,:model.pose_dim].reshape(z-a,52,6).clone();six[:,list(ROTATION_IDS)]=matrix_to_rotation_6d(projected)
        result[b,a:z,:model.pose_dim]=six.flatten(-2)
        # Smooth translation in world coordinates even if a future caller
        # uses a changing motion frame; bound whole curve, not each frame.
        frame=data.get('motion_frame',data['obj_pose'])[b,a:z]
        trans=x[b,a:z,root_start:root_start+3]
        world=torch.einsum('tij,tj->ti',frame[:,:3,:3],trans)+frame[:,:3,3]
        smooth=smooth_array(world,model.learned_gait_settings.stability_window,endpoint=True)
        delta=smooth-world
        scale=(.03/delta.norm(dim=-1).amax().clamp_min(.03)).clamp_max(1)
        world=world+scale*delta;max_shift=max(max_shift,float((scale*delta).norm(dim=-1).max()))
        result[b,a:z,root_start:root_start+3]=torch.einsum('tji,tj->ti',frame[:,:3,:3],world-frame[:,:3,3])
    model.last_gait_stabilizer_metrics=dict(enabled=True,window=model.learned_gait_settings.stability_window,max_root_shift_m=max_shift,root_endpoints_preserved=True,learned_step_creation=False)
    return result
