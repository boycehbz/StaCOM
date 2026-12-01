from contextlib import contextmanager

import torch

from torch.nn import functional as F

from mix.motion.objectives.raw_constraints import reduce_channels, robust

VERSION = 'v49_clock_identity_repair_20261116'

@contextmanager
def branch_clock(model, data, kind):
    previous = getattr(model, '_v49_training_clock', None)
    model._v49_training_clock = data if kind in ('direct','gt_rollout') else None
    try:
        yield
    finally:
        model._v49_training_clock = previous

def condition_plan(model, proposal, features, valid, observed=None):
    """V49 GT branches consume the very clock their pose target depicts.

Pred rollout and inference retain the original live V49 prediction. This is
not V50: no projected root landing, no shared plan, no sampling freeze.
The prediction is separately kept for the original planner supervision.
"""
    data = getattr(model, '_v49_training_clock', None)
    if data is None:
        return proposal
    from mix.motion.gait.event_book import rasterize
    from mix.motion.gait.walkpredict import option
    table = dict(proposal['book_table'])
    count=data['event_target_count'].detach().long()
    side=data['event_target_side'].detach().long()
    active=(torch.arange(side.shape[1],device=valid.device)[None]<count[:,None]).to(valid)
    table.update(start=data['event_target_start'].detach()+1,
        peak=data['event_target_peak'].detach(),end=data['event_target_end'].detach(),
        count=count,active=active,gates=active,side=side,
        side_probability=F.one_hot(side,2).to(valid),
        landing=data['event_target_landing'].detach(),
        height=data['event_target_height'].detach().clamp_min(.04))
    table['height_hint']=table['height']
    if observed is None:
        observed=features.new_zeros(*valid.shape,16)
    metric=torch.cat((proposal['trajectory_demand'],observed.detach()),-1)
    execution=model.event_book_executor(features.detach(),metric,table,valid)
    result=dict(proposal,book_table=table)
    result.update(rasterize(table,valid.shape[1],valid))
    result['execution_residual']=execution['execution_residual']*(option(model,'residual_bound',.02)/.15)
    return result

def predict_velocity(model,x,data,t):
    """Original V49 sparse forward, with a training-only clock selector."""
    from model.interaction import partner
    from model.sparse_planner import predict,revise_landing
    from mix.motion.gait import joint_sparse_plan
    from mix.motion.gait.walkpredict import descriptors
    from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS
    from mix.motion.gait.learned_gait import input_features
    from mix.motion.gait.trajectory_step_plan import feedback
    if len(x)%2 or not data.get('_paired_people',False):
        raise ValueError('Paired people required')
    valid=data['frame_valid'].to(x)
    if not torch.equal(valid,partner(valid)):
        raise ValueError('Partners require shared frame mask')
    for block in model.blocks:block.frame_mask=valid
    data=dict(data)
    if 'conditioning_contact_points' in data:
        for key in ('points','valid','normals'):data['contact_'+key]=data['conditioning_contact_'+key]
    b,frames=x.shape[:2];condition,obj=model._build_object_condition(data)
    features=input_features(model,condition+obj,data)
    proposal=predict(model,features,data)
    plan=condition_plan(model,proposal,features,valid)
    time=t[:,None,None].expand(b,frames,1)
    h=model.sequence_pos_encoder(model.motion_embed(torch.cat((x,time),-1))+condition
        +model.gait_plan_project(descriptors(plan).detach())*valid[...,None])
    h=h+joint_sparse_plan.condition(model,plan)*valid[...,None]
    emb=model.time_mlp(t*model.num_timesteps)[:,None].expand(-1,frames,-1)
    split=max(1,len(model.blocks)//2)
    for block in model.blocks[:split]:h=block(h,y=None,emb=emb,obj_features=obj,use_cross_attention=False)
    with torch.no_grad():
        provisional_velocity=model.out(h.detach())*model.integration_strength
        if getattr(model,'_v23_shared_root_override',None) is not None:
            from mix.motion.pair.coupled_generation import velocity as coupled_velocity
            provisional_velocity=coupled_velocity(model,x.detach(),data,t,provisional_velocity)
        provisional=model._decode_motion(x.detach()-t[:,None,None]*provisional_velocity,frame_valid=valid)
        observed=feedback(model,provisional,data,t)
    from mix.motion.pair.efficiency import enabled
    request=proposal['trajectory_demand'] if enabled(model) else None
    proposal=revise_landing(model,h,predict(model,features,data,observed,request=request),valid)
    model.last_proposed_plan_v49=proposal
    revised=condition_plan(model,proposal,features,valid,observed)
    h=h+model.gait_plan_project(descriptors(revised).detach())*valid[...,None]
    h=h+joint_sparse_plan.condition(model,revised)*valid[...,None]
    for block in model.blocks[split:]:h=block(h,y=None,emb=emb,obj_features=obj,use_cross_attention=False)
    velocity=model.out(h).clone()
    for i,j in enumerate(LEG_ROTATIONS):velocity[...,j*6:(j+1)*6]+=revised['execution_residual'][...,i*6:(i+1)*6]
    model.last_gait_plan=revised
    return velocity*model.integration_strength

@contextmanager
def feedback_identity(model, data):
    previous = getattr(model, '_v49_feedback_data', None)
    model._v49_feedback_data = data
    try:
        yield
    finally:
        model._v49_feedback_data = previous

def fix_feedback_identity(model, motion, data):
    from mix.motion.shape import apply_identity
    from mix.motion.pair.coupled_generation import pelvis_offset
    fixed = apply_identity(motion, data)
    # Identity must not translate the world pelvis used by the root planner.
    shift = (pelvis_offset(model, motion[..., 312:322])
             - pelvis_offset(model, fixed[..., 312:322]))
    return torch.cat((fixed[..., :322], fixed[..., 322:325]+shift,
                      fixed[..., 325:]), -1)

@torch.no_grad()
def execution_targets(plan, data):
    """Match same-foot events, then move only the lift clock to predicted time.

Bad/missing event counts remain planner errors, never extra generated steps.
No gradient reaches a phase mask. Every foot remains subject to penetration
and anatomical constraints, even if no valid event match exists.
"""
    from mix.motion.support_training import targets
    valid = data['frame_valid']
    teacher = targets(data)
    phase = plan['state'].detach().argmax(-1)
    stance = (phase == 0).to(valid)*valid[..., None]
    recorded = data['v2_teacher_stance']
    agreement = stance*recorded
    height = torch.full_like(stance, .002)
    swing = torch.zeros_like(stance)
    table = plan['book_table']
    clock = torch.arange(valid.shape[1], device=valid.device, dtype=valid.dtype)
    matched = []
    for actor in range(len(valid)):
        n = int(valid[actor].sum())
        for foot in (0, 1):
            candidates = [j for j in range(int(data['event_target_count'][actor]))
                          if int(data['event_target_side'][actor, j]) == foot]
            used = set()
            for event in range(table['start'].shape[1]):
                if not bool(table['active'][actor, event]) or int(table['side'][actor, event]) != foot:
                    continue
                start, end = (float(table[k][actor, event]) for k in ('start', 'end'))
                if end-start < 3 or start < 0 or end >= n:
                    continue
                choices = []
                for j in candidates:
                    if j in used:
                        continue
                    a, z = (float(data['event_target_'+k][actor, j]) for k in ('start', 'end'))
                    if a < 0 or z >= n or z-a < 3:
                        continue
                    if 'event_target_censored' in data and bool(data['event_target_censored'][actor, j].any()):
                        continue
                    overlap = min(end, z)-max(start, a)
                    if overlap <= 0:
                        continue
                    choices.append((overlap/(max(end,z)-min(start,a)), j, a, z))
                if not choices:
                    continue
                _, j, a, z = max(choices)
                used.add(j)
                peak = teacher['height'][actor, int(a):int(z)+1, foot].max()
                # Use a recorded complete step only, not toe pivots or an
                # arbitrary prediction. Existing V3 target supplies 4cm floor.
                if float(peak) < .025:
                    continue
                peak = peak.clamp(.04, .10)
                u = ((clock-start)/(end-start)).clamp(0, 1)
                inside = (clock >= start)&(clock < end)&(phase[actor, :, foot] != 0)&valid[actor].bool()
                arc = .002+peak*torch.sin(torch.pi*u).square()
                height[actor, :, foot] = torch.where(inside, torch.maximum(height[actor, :, foot], arc), height[actor, :, foot])
                swing[actor, :, foot] = torch.maximum(swing[actor, :, foot], inside.to(valid))
                matched.append(dict(actor=actor, foot=foot, predicted_event=event, teacher_event=j,
                                    start=start,end=end,teacher_start=a,teacher_end=z,peak=float(peak)))
    return dict(stance=stance, agreement=agreement, height=height, swing=swing,
                teacher=teacher, matched=matched,
                predicted_swing_gt_stance=int(((stance < .5)&(recorded > .5)&valid[...,None].bool()).sum()))

def support_losses(state, data, target):
    teacher = target['teacher']
    foot = state['world'][:, :, [7, 8]][..., [0, 2]]
    error = (foot-teacher['anchor']).norm(dim=-1)
    anchor = 2*reduce_channels(robust(error/.10)+robust(F.relu(error-.20)/.05),
                              teacher['support']*target['stance'])
    swing = 2*reduce_channels(robust((state['sole']-target['height'])/.03), target['swing'])
    relative = foot-state['world'][:, :, 0, None, [0, 2]]
    landing = 2*reduce_channels(robust((relative-teacher['root_relative']).norm(dim=-1)/.10)
                +robust((state['sole']-.002)/.02), teacher['touchdown']*target['stance'])
    return dict(v3_stance_anchor_loss=anchor, v3_swing_clearance_loss=swing,
                v3_touchdown_loss=landing)

def event_arc_loss(state, data, target, predicted_clock=True):
    """Teach a full leg excursion, independent of global root height.

One normalized loss per observed foot/event. A root lift cannot satisfy it,
and detached takeoff/touchdown baselines cannot be lowered to fake an arc.
No new step, world landing, heading target or straight-leg posture is added.
"""
    relative = state['sole']-state['world'][:, :, 0, 1, None]
    groups = {}
    for event in target['matched']:
        actor, foot = event['actor'], event['foot']
        start = event['start'] if predicted_clock else event['teacher_start']
        end = event['end'] if predicted_clock else event['teacher_end']
        a, z = int(start), int(end+0.999999)
        if z-a < 3 or z >= int(data['frame_valid'][actor].sum()):
            continue
        u = torch.arange(a,z+1,device=relative.device,dtype=relative.dtype)
        u = ((u-start)/(end-start)).clamp(0,1)
        value = relative[actor,a:z+1,foot]
        baseline = (1-u)*value[0].detach()+u*value[-1].detach()
        envelope = torch.sin(torch.pi*u).square()
        desired = envelope*event['peak']
        active = (u>0)&(u<1)
        if not predicted_clock:
            active &= target['swing'][actor,a:z+1,foot].bool()
        if not active.any():
            continue
        # Separate rising and lowering halves, so a lingering raised foot
        # cannot substitute for a finite ascent and descent.
        costs=[]
        for half in (active&(u<=.5), active&(u>.5)):
            if half.any():
                costs.append(robust((value-baseline-desired)[half]/.02).mean())
        groups.setdefault((actor,foot),[]).append(torch.stack(costs).mean())
    if not groups:
        return relative.sum()*0
    return 2*torch.stack([torch.stack(costs).mean() for costs in groups.values()]).mean()
