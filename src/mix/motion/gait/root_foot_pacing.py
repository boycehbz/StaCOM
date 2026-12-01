"""Opt-in horizontal root/foot coordination and rotation-space continuity.

A step's GT root travel and root-neutral foot progress define a relationship,
not a timer. Faster root progress cannot substitute for swinging the leg.
No gait-height gradient reaches root height, heading or body shape.
"""
import torch
import torch.nn.functional as F
from mix.motion.gait import learned_gait as g
from mix.motion.gait.root_step_stance import points, intervals

ROTATION_IDS=(0,1,2,3,4,5,6,7,8,9,10,11,12)
ANKLES=(7,8,10,11)


def root_progress_cost(root,local,gt_root,gt_local,gt_rotation):
    """Signed bilateral leg advancement coupled to horizontal pelvis travel.

    All moving windows enter, without predicted airborne thresholds or support
    lists. Preserve the teacher's sign: a planted leg moves backward relative
    to its pelvis; the opposite swing advances. Pure translation has zero
    relative leg displacement and receives a nonzero directional leg gradient.
    Half of the target is fixed teacher advancement, so stopping the root
    cannot remove the leg demand. The separate endpoint term preserves travel.
    No centimetres-per-second cap or fixed stepping timer is imposed.
    """
    p=points(local)[:,:,:3].mean(-2)
    q=points(gt_local.detach())[:,:,:3].mean(-2)
    loss=root.sum()*0+local.sum()*0;count=0
    for lag in (3,6,12,18):
        if len(root)<=lag:continue
        delta=(gt_root[lag:]-gt_root[:-lag]).detach().clone();delta[:,1]=0
        travel=delta.norm(dim=-1)
        moving=travel>.015
        if not moving.any():continue
        direction=delta/travel.clamp_min(.015)[:,None]
        # Compare feet in the same detached physical frame as the root travel.
        pp=torch.einsum('tij,tsj->tsi',gt_rotation.detach(),p)
        qq=torch.einsum('tij,tsj->tsi',gt_rotation.detach(),q)
        expected=((qq[lag:]-qq[:-lag])*direction[:,None]).sum(-1)
        actual=((pp[lag:]-pp[:-lag])*direction[:,None]).sum(-1)
        root_travel=((root[lag:]-root[:-lag])*direction).sum(-1)
        ratio=(expected/travel.clamp_min(.015)[:,None]).clamp(-3,3).detach()
        target=expected+.5*ratio*(root_travel-travel)[:,None]
        loss=loss+g.robust(actual-target,.05)[moving].sum()
        count+=int(moving.sum())*2
    return loss/max(count,1)


def rotation_jitter(rotation, teacher=None):
    """Changes in relative rotations, not raw 6D vectors or speed itself.

    Constant angular velocity is free. Abrupt reversals are penalized even if
    arbitrary scaling of a 6D representation makes its differences tiny.
    Inputs T,J,3,3. Chord residual avoids acos's singular gradient at identity.
    """
    if len(rotation)<3:return rotation.sum()*0
    increment=rotation[:-1].transpose(-1,-2)@rotation[1:]
    residual=increment[1:]-increment[:-1]
    tolerance=rotation.new_tensor(.012)
    if teacher is not None and len(teacher)>=3:
        inc=teacher[:-1].transpose(-1,-2)@teacher[1:]
        tolerance=torch.quantile((inc[1:]-inc[:-1]).detach().abs(),.95,dim=0).clamp_min(.012)
    return g.robust(F.relu(residual.abs()-tolerance),.04).mean()


def ankle_reference(rotation,teacher,labels):
    """Supervise the actual ankle/toe orientation; no zero swing speed loss."""
    result=rotation.sum()*0
    for side,ids in enumerate(((7,10),(8,11))):
        error=g.robust(rotation[:,list(ids)]-teacher[:,list(ids)].detach(),.25).mean((-1,-2,-3))
        result=result+(error*(.25+.75*(labels[:,side]!=0))).mean()/2
    return result


def coordination(root,local,gt_root,gt_local,gt_rotation,labels):
    """Root cannot get ahead of the measured swing progress beyond 1.5 cm.

    Root error is measured relative to original-time GT within a step. Leg
    advancement is in the pelvis frame, so root translation cannot fake it.
    Only GT segments with real horizontal travel enter; standing is legal.
    Root can move throughout a swing; no discontinuous stop/go or fixed period.
    """
    zero=root.sum()*0+local.sum()*0;loss=zero;count=0
    p=points(local).mean(-2);q=points(gt_local.detach()).mean(-2)
    for side in (0,1):
        for a,z in intervals(labels[:,side]!=0):
            if z-a<3:continue
            travel=(gt_root[z]-gt_root[a]).detach().clone();travel[1]=0
            distance=travel.norm()
            if float(distance)<.02:continue
            direction=travel/distance
            local_direction=gt_rotation[a].detach().T@direction
            # Relative leg advance must be forward for this particular step.
            expected=((q[a:z+1,side]-q[a,side])*local_direction).sum(-1)
            advance=expected[-1]
            if float(advance)<.04:continue
            actual=((p[a:z+1,side]-p[a,side])*local_direction).sum(-1)
            root_delta=((root[a:z+1]-root[a])*direction).sum(-1)
            desired=((gt_root[a:z+1]-gt_root[a])*direction).sum(-1).detach()
            ratio=(distance/advance).clamp(.2,2.).detach()
            lead=root_delta-desired-ratio*(actual-expected)
            loss=loss+g.robust(F.relu(lead-.015),.05).sum();count+=z-a+1
    return loss/max(count,1),count


def horizontal_root(model,x,data,detached_world):
    """Only world XZ translation is live; root orientation/Y/shape are frozen."""
    start=model.pose_dim+model.shape_dim
    frame=data.get('motion_frame',data['obj_pose'])[...,:3,:3].detach()
    delta=torch.einsum('btij,btj->bti',frame,x[...,start:start+3])
    delta=delta*delta.new_tensor([1.,0.,1.])
    return detached_world[:,:,0].detach()+delta-delta.detach()


def travel_completion(root,gt_root,labels):
    """Waiting within a step must not turn into abandoning its displacement.

    Preserve both clip displacement and each observed moving step's endpoint.
    This fixes the one-sided lead cost's 'move less' escape without imposing
    constant root speed inside the step. Horizontal only, no root-Y force.
    """
    if len(root)<2:return root.sum()*0
    def error(a,z):
        delta=(root[z]-root[a])-(gt_root[z]-gt_root[a]).detach()
        return g.robust(delta[[0,2]],.05).mean()
    result=error(0,len(root)-1);step=root.sum()*0;count=0
    for side in (0,1):
        for a,z in intervals(labels[:,side]!=0):
            if z-a<3:continue
            if float((gt_root[z]-gt_root[a])[[0,2]].detach().norm())<.02:continue
            step=step+error(a,z);count+=1
    return result+step/max(count,1)


def coordinated_stance(root,world,labels,fps):
    # This second route gives the root the same world-fixed support-foot
    # requirement already seen by the legs. Swing is exactly released.
    p=points(world-world[:,:1]+root[:,None])
    if len(p)<2:return p.sum()*0
    support=labels==0;pair=support[1:]&support[:-1]
    speed=torch.diff(p,dim=0)[...,[0,2]]*fps
    values=g.robust(speed,.25).mean((-1,-2))
    return (values*pair).sum()/pair.sum().clamp_min(1)
