import torch

import torch.nn.functional as F

from mix.motion.gait import event_book as eb

from mix.motion.gait.walkpredict import foot_centers, mean, robust, stance_anchor_cost

from mix.motion.gait.trajectory_step_plan import yaw_axes, local_xz

def detach_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach()
    if isinstance(value, dict):
        return {k: detach_tree(v) for k, v in value.items()}
    return value

def height_floor(model, plan, valid):
    """A 4cm APEX floor with smooth takeoff/landing; larger targets survive."""
    table = dict(plan['book_table'])
    raw_height = table['height']
    table['height'] = raw_height.clamp_min(model.v3_plan_authority_settings.get('apex_floor_m', .04))
    result = dict(plan)
    result.update(eb.rasterize(table, valid.shape[1], valid))
    result.update(book_table=table, execution_height=table['height'], raw_execution_height=raw_height)
    return result

def planning_terms(model, plan, target, valid, truth=None, ground=0., sole=None, data=None):
    """GT comparison is confined to planning outputs, including revised goals."""
    from mix.motion.gait.plan_step_acceptance import proposals
    plan = proposals(plan)
    original_target = target
    from mix.motion.gait import strict_step_plan as strict
    if strict.enabled(model):
        effective_count,_=strict.effective_demands(model,target,truth,valid,ground)
        lo,hi=strict.count_bounds(effective_count)
        chosen=plan['book_table']['count'].detach().maximum(lo).minimum(hi)
        target=strict.flexible_target(target,chosen)
    calibrated = dict(target, height=target['height'].clamp_min(
        model.v3_plan_authority_settings.get('apex_floor_m', .04)))
    from mix.motion.gait import actual_stance_timing
    time_target=(actual_stance_timing.teacher(plan,original_target,valid)
                 if actual_stance_timing.enabled(model) else None)
    terms = eb.supervision(plan['book'], plan, calibrated, valid,flexible_count=strict.enabled(model),
                           actual_time_target=time_target)
    mask = (torch.arange(eb.MAX_EVENTS, device=valid.device)[None] < target['count'][:, None]).to(valid)
    # Supervise the pre-floor height too: a clipped output must not kill the
    # gradient that teaches a larger-than-minimum target.
    terms['execution_peak_height'] = mean(robust(
        plan['raw_execution_height']-calibrated['height'], .04), mask)
    # eb.supervision evaluates raw landing coordinates. Check the actual safe,
    # backbone-revised landing as well; hidden features are detached upstream.
    landing_mask = mask*(1-target['censored'][..., 1])
    terms['revised_landing'] = mean(robust(
        plan['book_table']['landing']-target['landing'], .15).mean(-1), landing_mask)
    terms['landing_adjustment'] = .1*(plan['landing_adjustment']/.04).square().mean()
    from mix.motion.gait import landing_target
    if landing_target.enabled(model):
        terms['excess_airborne_duration'] = landing_target.duration_cost(
            plan, valid, model.motion_fps,
            model.v3_plan_authority_settings.get('max_swing_s', 1.2),
            model.v3_plan_authority_settings.get('max_rise_s', .8),
            model.v3_plan_authority_settings.get('max_lower_s', .67))
    from mix.motion.gait import joint_sparse_plan
    if joint_sparse_plan.enabled(model):
        terms.update(joint_sparse_plan.losses(model, plan, original_target, truth, valid, sole, data))
    return terms

def ground_height(data, valid, default=0.):
    value = torch.as_tensor(data.get('ground_height', default), device=valid.device, dtype=valid.dtype)
    if value.ndim == 1:
        value = value[:, None]
    return torch.broadcast_to(value, valid.shape)

def swing_path(feet, plan, axes, valid, landing_goals=None):
    """One world-space path per predicted event, anchored to its support foot.

    The launch and support anchor are observations with no gradient. Endpoints
    and progress come from the predicted plan only. At touchdown the target is
    also checked against the contemporaneous support foot (below).
    """
    table = detach_tree(plan['book_table'])
    target = feet.detach().clone()
    mask = valid.new_zeros(*valid.shape, 2)
    for b in range(len(feet)):
        n = int(valid[b].sum())
        for k in range(int(table['count'][b])):
            start, end = float(table['start'][b,k]), float(table['end'][b,k])
            if end <= 0 or start >= n-1:
                continue
            a, z = max(0, int(start)), min(n-1, int(torch.ceil(table['end'][b,k])))
            side = int(table['side'][b,k])
            offset = feet.new_zeros(3)
            offset[[0,2]] = table['landing'][b,k]
            support = feet[b,a,1-side].detach()
            goal = (support + axes[b,a].detach() @ offset if landing_goals is None
                    else landing_goals[b,k].detach())
            launch = feet[b,a,side].detach()
            # A clipped initial event starts from the observed partial pose.
            progress = (torch.arange(a,z+1,device=feet.device,dtype=feet.dtype)-max(0.,start)) / max(end-max(0.,start),1.)
            progress = progress.clamp(0,1)
            progress = progress.square()*(3-2*progress)
            target[b,a:z+1,side] = launch + progress[:,None]*(goal-launch)
            mask[b,a:z+1,side] = valid[b,a:z+1]
    return target.detach(), mask

def execution_terms(world, sole, valid, plan, rotation, ground, phase_foot_repair=False,
                    support_marker_gain=4., clearance_band=False, clearance_allowance=.03,
                    clearance_scale=.02,apex_scale=.01,apex_gain=1.,
                    landing_goals=None, landing_radius=.05):
    """No GT argument: predicted plan is the only leg clock and trajectory."""
    plan = detach_tree(plan)
    state = plan['state']
    support, rising, lowering = state.unbind(-1)
    swing = rising+lowering
    pair = valid[:,1:]*valid[:,:-1]
    feet = foot_centers(world)
    markers = world[:,:,[60,61,62,63,64,65]].reshape(*valid.shape,2,3,3)
    heights = markers[...,1]-ground[...,None,None]
    desired = plan['height_target']
    # Normalise phases separately: long stance segments cannot dilute swing.
    rise_cost = mean(robust(sole-desired,.04),rising*valid[...,None])
    lower_cost = mean(robust(sole-desired,.04),lowering*valid[...,None])
    if clearance_band:
        from mix.motion.gait.phase_clearance import cost as clearance_cost
        height_cost=clearance_cost(sole,plan,clearance_allowance,clearance_scale)
        rise_cost=mean(height_cost,rising*valid[...,None])
        lower_cost=mean(height_cost,lowering*valid[...,None])
    planted = mean(robust(F.relu(sole.abs()-.012),.03),support*valid[...,None])
    baseline = world.new_tensor([.005,.005,.015])
    flat = mean(robust(F.relu((heights-baseline).abs()-.01),.03).mean(-1),support*valid[...,None])
    # Penalise each material foot marker; a rotating foot cannot hide behind
    # a stationary average. All these forces release on a predicted swing.
    velocity = markers[:,1:]-markers[:,:-1]
    stance_pair = support[:,1:]*support[:,:-1]*pair[...,None]
    slide = mean(robust(velocity[...,[0,2]],.01).mean((-1,-2)),stance_pair)
    packed = markers.flatten(2,3)
    anchor = stance_anchor_cost(packed,support.repeat_interleave(3,-1),valid)
    anchor = mean(anchor,support.repeat_interleave(3,-1)*valid[...,None])
    axes = yaw_axes(rotation.detach())
    path, path_mask = swing_path(feet,plan,axes,valid,landing_goals)
    if landing_goals is None:
        horizontal = mean(robust((feet-path)[...,[0,2]],.08).mean(-1),path_mask*swing)
    else:
        from mix.motion.gait.landing_target import region_cost
        horizontal = mean(region_cost(feet,path,landing_radius),path_mask*swing)
    travel = mean(robust(((feet[:,1:]-feet[:,:-1])-(path[:,1:]-path[:,:-1]))[...,[0,2]],.02).mean(-1),
                  path_mask[:,1:]*path_mask[:,:-1]*pair[...,None])
    # A signed target increment rewards rise AND fall; hovering at the apex
    # cannot satisfy the descending half. No universal air-speed penalty.
    height_velocity = mean(robust((sole[:,1:]-sole[:,:-1])-(desired[:,1:]-desired[:,:-1]),.01),
                           torch.maximum(swing[:,1:],swing[:,:-1])*pair[...,None])
    if clearance_band:
        from mix.motion.gait.phase_clearance import height_direction
        height_velocity=height_direction(sole,plan,valid)
    heel = heights[...,2]
    pitch = mean(robust(F.relu(heights[...,:2]-heel[...,None].detach()-.005),.025),valid[...,None,None])
    support_pitch = world.sum()*0
    if phase_foot_repair:
        from mix.motion.refinement.foot_execution_repair import physical_terms
        physical = physical_terms(heights, sole, state)
        flat = mean(physical['markers'], physical['support']*valid[...,None])
        planted = mean(physical['sole'], physical['support']*valid[...,None])
        support_pitch = mean(physical['flat'], physical['support']*valid[...,None])
        pitch = mean(physical['toe_up'], physical['swing']*valid[...,None])
    lateral = local_xz(feet[:,:,0]-feet[:,:,1],axes)[...,0]
    spacing_mask = (support.prod(-1)+lowering.max(-1).values).clamp_max(1)*valid
    spacing = mean(robust(F.relu(.12-lateral),.03),spacing_mask)
    # Shape plausibility is phase-free. Restrict knee lateral collapse/twist
    # using its hip->ankle plane; sagittal flexion remains free, with AMP and
    # the existing anatomical rotation envelope teaching natural articulation.
    hip, knee, ankle = world[:,:,[1,2]],world[:,:,[4,5]],world[:,:,[7,8]]
    axis = ankle-hip
    along = ((knee-hip)*axis).sum(-1,keepdim=True)/axis.square().sum(-1,keepdim=True).clamp_min(1e-6)
    knee_offset = knee-(hip+along.clamp(0,1)*axis)
    local_knee = torch.einsum('btji,btsj->btsi',axes,knee_offset)
    knee_sideways = mean(robust(F.relu(local_knee[...,0].abs()-.08),.05),valid[...,None])
    # High-frequency error RELATIVE TO the desired path: a smooth fast swing
    # is legal. Constant offsets remain the responsibility of tracking terms.
    expected = path.clone()
    expected[...,1] = desired + (feet[...,1]-sole).detach()
    residual = feet-expected
    jerk = residual[:,3:]-3*residual[:,2:-1]+3*residual[:,1:-2]-residual[:,:-3]
    consecutive = valid[:,3:]*valid[:,2:-1]*valid[:,1:-2]*valid[:,:-3]
    jitter = mean(robust(jerk,.03).mean((-1,-2)),consecutive)
    if clearance_band:
        # GT teacher supplies vertical dynamics. Do not add a second vertical
        # objective tied to the exact minimum-clearance envelope.
        jitter=mean(robust(jerk[...,[0,2]],.03).mean((-1,-2)),consecutive)
    landing_terms = []
    table = plan['book_table']
    for b in range(len(world)):
        n = int(valid[b].sum())
        for k in range(int(table['count'][b])):
            a, end = float(table['start'][b,k]), float(table['end'][b,k])
            if end < 0 or end > n-1 or a >= n:
                continue
            z = min(n-1,max(0,int(round(end))))
            side = int(table['side'][b,k])
            if landing_goals is None:
                actual = local_xz(feet[b,z,side]-feet[b,z,1-side],axes[b,max(0,int(a))])
                landing_terms.append(robust(actual-table['landing'][b,k],.08).mean())
            else:
                landing_terms.append(region_cost(feet[b,z,side],landing_goals[b,k],landing_radius))
    landing = torch.stack(landing_terms).mean() if landing_terms else world.sum()*0
    result = dict(rise_tracking=rise_cost,lower_tracking=lower_cost,actual_landing=planted,
                planted_markers=flat,support_slide=slide,support_anchor=anchor,
                swing_path=horizontal,swing_travel=travel,height_velocity=height_velocity,
                toe_pitch=pitch,foot_spacing=spacing,knee_sideways=knee_sideways,
                leg_jitter=jitter,landing_plan_agreement=landing)
    if phase_foot_repair:
        result['support_pitch'] = support_pitch
        result['planted_markers'] = support_marker_gain*flat
    if clearance_band:
        from mix.motion.gait.phase_clearance import apex_loss
        result['apex_clearance']=apex_gain*apex_loss(sole,plan,valid,apex_scale)
    return result

WEIGHTS = dict(rise_tracking=4.,lower_tracking=4.,actual_landing=2.,planted_markers=1.,
               support_slide=1.,support_anchor=1.,swing_path=2.,swing_travel=.5,
               height_velocity=.5,toe_pitch=.5,foot_spacing=1.,knee_sideways=.5,
               leg_jitter=.05,landing_plan_agreement=2.,support_pitch=2.,apex_clearance=2.,
               gt_plan_chain=2.,gt_plan_velocity=.5,gt_plan_rotation=2.,gt_plan_direction=.5,
               landing_settle=2.)

def losses(model,x,data,t,target_native):
    from mix.motion.gait.event_book_cache import KEYS
    from mix.motion.refinement.foot_landing_repair import leg_surface
    from mix.motion.gait.locomotion import world_points
    from mix.motion.gait.learned_gait import NAMES
    target = data.get('_event_book_target')
    if target is None:
        target = {k:data['event_target_'+k] for k in KEYS}
    from mix.motion.gait import landing_target
    target = landing_target.canonical_gt_target(model,target,data,target_native)
    plan = model.last_gait_plan
    valid = data['frame_valid'].to(x)
    target_world=world_points(target_native.detach(),data)
    head = planning_terms(model,plan,target,valid,target_world,
                          data.get('ground_height',model.ground_height),data['gt_sole_height'],data)
    native,sole = leg_surface(model,x,data)
    rotation = data['motion_frame'][...,:3,:3]@model.rotations(x)[:,:,0].detach()
    world = world_points(native,data)
    goals = (landing_target.event_goals(foot_centers(world),plan,
             model.last_motion_plan['rotation'],valid,
             model.last_motion_plan.get('position'),model.v3_plan_authority_settings) if landing_target.enabled(model) else None)
    from mix.motion.gait import soft_leg_execution
    from mix.motion.gait.plan_gt_teacher import enabled as teacher_enabled, losses as teacher_losses
    teaching=None
    execution_plan=plan
    if soft_leg_execution.enabled(model) and teacher_enabled(model):
        teaching=teacher_losses(model,x,data,plan,target,valid,native,sole)
        execution_plan=soft_leg_execution.height_plan(plan,model.last_plan_gt_teacher)
    from mix.motion.refinement.foot_execution_repair import enabled as repair_enabled
    from mix.motion.gait.phase_clearance import enabled as band_enabled
    terms = execution_terms(world,sole,valid,execution_plan,rotation,
                            ground_height(data,valid,model.ground_height),repair_enabled(model),
                            model.v3_plan_authority_settings.get('support_marker_gain',4.),
                            band_enabled(model),model.v3_plan_authority_settings.get('clearance_allowance_m',.03),
                            model.v3_plan_authority_settings.get('clearance_deficit_scale_m',.02),
                            model.v3_plan_authority_settings.get('apex_deficit_scale_m',.01),
                            model.v3_plan_authority_settings.get('apex_training_gain',1.),
                            goals,landing_target.radius(model))
    if teacher_enabled(model):
        terms.update(teaching if teaching is not None else teacher_losses(model,x,data,plan,target,valid,native,sole))
    if model.v3_plan_authority_settings.get('stance_execution',False):
        from mix.motion.gait.stance_execution import terms as stance_terms
        # Replace the old slip/anchor/landing terms rather than stacking them.
        terms.update(stance_terms(world,sole,valid,plan,rotation,model.motion_fps,
                                 goals,landing_target.radius(model)))
    from mix.motion.gait import bounded_stance
    if bounded_stance.enabled(model):
        # Touchdown tracks the planned region above; once planted, the observed
        # foot position is the fixed stance anchor used by final refinement.
        terms.update(bounded_stance.terms(world,plan,valid,model.motion_fps,
                     model.v3_plan_authority_settings.get('stance_radius_m',.01),
                     model.v3_plan_authority_settings.get('stance_training_profile','steep')))
    result = {name+'_loss':x.sum()*0 for name in NAMES}
    from mix.motion.gait import joint_sparse_plan
    result['gait_prediction_loss'] = eb.total_loss(
        {k:v for k,v in head.items() if k != 'excess_airborne_duration'
         and not k.startswith('joint_')
         and not (joint_sparse_plan.enabled(model) and k == 'book_landing')})
    if joint_sparse_plan.enabled(model):
        result['gait_prediction_loss'] += joint_sparse_plan.weighted_loss(model, head)
    if landing_target.enabled(model):
        result['gait_prediction_loss'] += model.v3_plan_authority_settings.get(
            'excess_airborne_duration_weight',4.)*head['excess_airborne_duration']
    from mix.motion.gait import strict_step_plan as strict
    if strict.enabled(model):
        extra=strict.losses(model,plan,target,data,world,target_world)
        result['gait_prediction_loss'] += sum(strict.WEIGHTS[k]*v for k,v in extra.items())
        head.update(extra)
    weights=dict(WEIGHTS)
    if soft_leg_execution.enabled(model):weights.update(soft_leg_execution.WEIGHTS)
    if bounded_stance.enabled(model):weights.update(bounded_stance.WEIGHTS)
    result['gait_execution_loss'] = sum(weights[k]*v for k,v in terms.items())
    result.update(step_event_prediction_loss=x.sum()*0,step_event_execution_loss=x.sum()*0,
                  step_planner_responsibility_loss=x.sum()*0)
    model.last_event_book_losses = {k:float(v.detach()) for k,v in {**head,**terms}.items()}
    model.last_v3_motion = x
    return result
