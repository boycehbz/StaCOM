"""Actual-body reach and root/landing coordination, isolated to double v4."""
import torch
import torch.nn.functional as F
from mix.motion.objectives.repair_losses import mean, huber
from mix.motion.gait.locomotion import world_points
from mix.motion.gait.strict_step_plan import sample
from mix.motion.gait.trajectory_step_plan import yaw_axes


def arm_lengths(native):
    return ((native[:,:,[16,17]]-native[:,:,[18,19]]).norm(dim=-1)
            +(native[:,:,[18,19]]-native[:,:,[20,21]]).norm(dim=-1)
            +(native[:,:,[20,21]]-native[:,:,[28,43]]).norm(dim=-1)).detach()


def root_reach(native, contacts, root=None, margin=.02):
    """Numerically actual shoulders; gradients only move the pelvis.

    No GT shoulder, label-expanded bone budget, or torso/shape gradient can
    satisfy this constraint. Local IK still has its separate hand objectives.
    """
    if root is None: root=native[:,:,0]
    shoulders=root[:,:,None]+(native[:,:,[16,17]]-native[:,:,:1]).detach()
    return F.relu((shoulders-contacts.detach()).norm(dim=-1)-arm_lengths(native)+margin)


def agreement(root, planned, truth, valid):
    # Keep a floor; simultaneously train the planner against recorded roots.
    confidence=.25+.75*torch.exp(-((planned.detach()-truth).norm(dim=-1)/.15).square())
    return mean(huber(root-planned.detach(),.05)*confidence[...,None],valid)


def support_terms(native, planned, rotation, table, valid):
    """Actual hip and ankle versus the SAME root-anchored event landing.

    Measured ankle height and hip/foot offsets are stopped observations.
    Leg lengths cannot grow and event gate/count cannot erase violations.
    Contact phases only turn on already generated events; no GT inference.
    """
    root=native[:,:,0]
    endroot=sample(planned,table['end'])
    axes=yaw_axes(sample(rotation,table['end']))
    offset=F.pad(table['landing'][...,:1],(0,2))+F.pad(table['landing'][...,1:],(2,0))
    goal=endroot+(axes@offset[...,None]).squeeze(-1)
    bi=torch.arange(len(root),device=root.device)[:,None]
    ki=torch.arange(table['end'].shape[1],device=root.device)[None]
    side=table['side']
    # This term checks XZ/root coordination; mesh sole objectives handle Y.
    ankle=native[:,:,[7,8]]
    endankle=sample(ankle,table['end'])[bi,ki,side]
    marker=native[:,:,60:66].reshape(*valid.shape,2,3,3).mean(-2)
    marker_to_ankle=sample((ankle-marker).detach(),table['end'])[bi,ki,side]
    goal=goal+marker_to_ankle
    goal=torch.stack((goal[...,0],endankle[...,1].detach(),goal[...,2]),-1)
    hips=root[:,:,None]+(native[:,:,[1,2]]-native[:,:,:1]).detach()
    hips=hips[:,:,None].expand(-1,-1,side.shape[1],-1,-1).gather(
        3,side[:,None,:,None,None].expand(-1,valid.shape[1],-1,1,3)).squeeze(3)
    length=((native[:,:,[1,2]]-native[:,:,[4,5]]).norm(dim=-1)
            +(native[:,:,[4,5]]-ankle).norm(dim=-1)).detach()
    length=length[:,:,None].expand(-1,-1,side.shape[1],-1).gather(
        3,side[:,None,:,None].expand(-1,valid.shape[1],-1,1)).squeeze(3)
    clock=torch.arange(valid.shape[1],device=root.device,dtype=root.dtype)[None,:,None]
    next_start=torch.cat((table['start'][:,2:],valid.sum(1)[:,None].expand(-1,2)),1)
    gate=table['active'].detach()*((table['end']>=0)&(table['end']<valid.sum(1)[:,None]-1)).detach()
    weight=torch.sigmoid((clock-table['end'].detach()[:,None])/2.)
    weight=weight*torch.sigmoid((next_start.detach()[:,None]-clock)/2.)*gate[:,None]*valid[...,None]
    excess=F.relu((hips-goal[:,None]).norm(dim=-1)-.98*length)
    support=mean(huber(excess/.05,1.),weight)
    # Both actual root/legs and planned root/landing get the touchdown signal.
    landing=mean(huber((endankle-goal)[...,[0,2]],.03),gate)
    return support,landing


def losses(model,motion,native,data):
    world=world_points(native,data)
    truth=world_points(data['native_joints'].detach(),data)
    valid=data['frame_valid'].to(world)
    contact=world_points(data.get('conditioning_contact_points',data['contact_points']).squeeze(2),data)
    active=data.get('conditioning_contact_valid',data['contact_valid']).squeeze(2).detach()*valid[...,None]
    # A recorded release does not teach a large relocation towards a false
    # positive. Keep a small nonzero weight and report ungated reach at eval.
    confidence=.1+.9*data['contact_valid'].squeeze(2).detach()
    plan=model.last_motion_plan
    support,landing=support_terms(world,plan['position'],plan['rotation'],
                                  model.last_gait_plan['book_table'],valid)
    values=dict(actual_root_reach=mean(huber(root_reach(world,contact)/.05,1.)*confidence,active),
                actual_plan_reach=mean(huber(root_reach(world,contact,plan['position'])/.05,1.)*confidence,active),
                actual_root_agreement=agreement(world[:,:,0],plan['position'],truth[:,:,0],valid),
                actual_support=support,actual_landing=landing)
    teacher=data.get('_gt_plan_teacher',getattr(model,'last_plan_gt_teacher',None))
    if teacher is None: raise RuntimeError('A coherent aligned teacher is required')
    rotations=model.rotations(motion)
    teacher_rot=model.rotations(teacher['teacher_motion'].detach()).detach()
    # Direct hip/knee rotation supervision sees axial twisting that joint
    # positions (and knee internal angles alone) miss.
    ids=[1,2,4,5]
    values['leg_local'] = mean((rotations[:,:,ids]-teacher_rot[:,:,ids]).square().sum((-1,-2))/8,valid)
    model.last_coordination_metrics=dict(active_reach_excess_m=float(mean(root_reach(world,contact,margin=0),active).detach()),
        actual_root_plan_error_m=float(mean((world[:,:,0]-plan['position']).norm(dim=-1),valid).detach()))
    return {k+'_loss':v*model.coordination_weights[k] for k,v in values.items()}


def solver_reach(native,target,active):
    excess=root_reach(native,target,margin=.02)
    cost=(huber(excess/.05,1.)*active).sum(-1)/active.sum(-1).clamp_min(1)
    physical=root_reach(native,target,margin=0)*active
    return cost,physical.amax(-1)


def acceptable(trial,reference,frame):
    """Sequence-level veto, never splice individual frames on rejection."""
    mask=frame>.5
    def maximum(v):return torch.where(mask,v,0.).amax(1)
    def average(v):return (v*frame).sum(1)/frame.sum(1).clamp_min(1)
    good=torch.ones(len(frame),device=frame.device,dtype=torch.bool)
    # Absolute tolerances are recorded numerical allowances, not pass labels.
    for key,tolerance in [('actual_reach',.005),('floor',.003),('gap',.005),('collision',.003)]:
        good=good&(maximum(trial[key])<=maximum(reference[key])+tolerance)
        good=good&(average(trial[key])<=average(reference[key])+.001)
    for key in ('root_acceleration','joint_acceleration'):
        if key not in trial:continue
        weight=trial['triple']
        def acceleration(value):
            while value.ndim>weight.ndim:value=value.mean(-1)
            return (value*weight).sum(1)/weight.sum(1).clamp_min(1)
        good=good&(acceleration(trial[key])<=1.02*acceleration(reference[key])+.1)
    return good
