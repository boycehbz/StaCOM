import torch

from torch import nn

import torch.nn.functional as F

from mix.motion.gait import event_book as eb

from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS

from mix.motion.gait.trajectory_step_plan import yaw_axes, local_xz

def init(model, config):
    model.walkpredict_v3_enabled = bool(getattr(config, 'walkpredict_v3_enabled', False))
    if not model.walkpredict_v3_enabled:
        return
    if not model.event_book_enabled:
        raise ValueError('v3 requires the whole-window event book')
    model.walkpredict_v3_settings = dict(getattr(config, 'walkpredict_v3_settings', {}))
    model.v3_plan_authority_enabled = bool(getattr(config, 'v3_plan_authority_enabled', False))
    model.v3_plan_authority_settings = dict(getattr(config, 'v3_plan_authority_settings', {}))
    model.event_book_executor.separate_residual_features = model.v3_plan_authority_enabled
    model.event_book_executor.height_floor = 0.
    model.event_book_executor.height_range = .60
    model.event_book_executor.event_output.bias.data[1] = -2.8
    model.gait_plan_project = nn.Sequential(nn.Linear(15, model.latent_dim), nn.SiLU(),
                                            nn.Linear(model.latent_dim, model.latent_dim))
    model.gait_landing_adjust = nn.Sequential(nn.LayerNorm(model.latent_dim),
                                              nn.Linear(model.latent_dim, 2))
    nn.init.normal_(model.gait_landing_adjust[-1].weight, std=.001)
    nn.init.zeros_(model.gait_landing_adjust[-1].bias)
    # These old heads are neither used nor optimized in v3. Preserve old formats.
    del model.learned_gait_head, model.learned_gait_leg, model.trajectory_step_head

def option(model, key, default):
    return model.walkpredict_v3_settings.get(key, default)

def safe_landing(landing, side, margin=.12):
    # SMPL pelvis local +X is anatomical LEFT (joint1), not anatomical right.
    sign = 1 - 2 * side.to(landing)
    lateral = margin + F.softplus(sign * landing[..., 0] - margin, beta=20.)
    return torch.stack((sign * lateral, .85 * torch.tanh(landing[..., 1] / .85)), -1)

def descriptors(plan):
    return torch.cat((plan['state'].flatten(-2), plan['time_to_land'],
                      plan['landing_offset'].flatten(-2),
                      plan['remaining_steps'][..., None] / eb.MAX_EVENTS,
                      plan['height_target'] / .1), -1)

def predict(model, features, data, feedback=None):
    from mix.motion.gait.trajectory_step_plan import demand
    valid = data['frame_valid'].to(features)
    request = demand(model, data)
    if feedback is None:
        feedback = features.new_zeros(*valid.shape, 16)
    metric = torch.cat((request, feedback.detach()), -1)
    if getattr(model, 'v3_plan_authority_enabled', False):
        features, metric = features.detach(), metric.detach()
    from mix.motion.gait.vertical_plan import enabled as vertical_enabled, inputs as vertical_inputs
    vertical = vertical_inputs(model, data) if vertical_enabled(model) else None
    book = model.event_book_head(features, metric, valid, vertical=vertical)
    table = eb.schedule(book, features.shape[1])
    from mix.motion.gait import joint_sparse_plan
    if joint_sparse_plan.enabled(model):
        table, root_delta = joint_sparse_plan.write(model, book, table, valid)
    table['landing'] = safe_landing(table['landing'], table['side'],
                                    (.06 if model.v3_plan_authority_settings.get('root_anchored_landing', False)
                                     else option(model, 'landing_width_m', .12)))
    if joint_sparse_plan.enabled(model):
        table = joint_sparse_plan.project(model, table)
    plan = model.event_book_executor(features, metric, table, valid)
    if joint_sparse_plan.enabled(model):
        plan['sparse_root_delta'] = root_delta
    if getattr(model, 'v3_plan_authority_enabled', False):
        from mix.motion.gait.plan_authority import height_floor
        plan = height_floor(model, plan, valid)
    plan.update(book=book, trajectory_demand=request, execution_feedback=feedback.detach())
    # .15*tanh from the legacy executor becomes <= .02 normalized velocity.
    # The former unbounded learned_gait_leg residual is removed entirely.
    plan['execution_residual'] *= option(model, 'residual_bound', .02) / .15
    return plan

def revise_landing(model, hidden, plan, valid):
    """One bounded adjustment per event, shared across all of its frames."""
    table = plan['book_table']
    if getattr(model, 'v3_plan_authority_enabled', False):
        hidden = hidden.detach()
    times = torch.arange(hidden.shape[1], device=hidden.device, dtype=hidden.dtype)[None, :, None]
    mid = (table['start'] + table['end'])[:, None] / 2
    width = ((table['end'] - table['start']) / 2).clamp_min(3)[:, None]
    attention = torch.exp(-.5 * ((times - mid) / width).square()) * valid[..., None]
    pooled = torch.einsum('btk,btd->bkd', attention, hidden) / attention.sum(1).clamp_min(1e-5)[..., None]
    delta = option(model, 'landing_adjust_m', .04) * torch.tanh(model.gait_landing_adjust(pooled))
    raw = table['landing'] + delta
    sign = 1 - 2 * table['side'].to(raw)
    # Projection can only remove the unsafe part of the <=4cm correction.
    revised = torch.stack((sign * (sign * raw[..., 0]).clamp_min(.06 if model.v3_plan_authority_settings.get('root_anchored_landing', False) else option(model, 'landing_width_m', .12)), raw[..., 1]), -1)
    table = dict(table, landing=revised)
    from mix.motion.gait import joint_sparse_plan
    if joint_sparse_plan.enabled(model):
        table = joint_sparse_plan.project(model, table)
        revised = table['landing']
    result = dict(plan)
    result.update(eb.rasterize(table, hidden.shape[1], valid))
    result.update(book_table=table, landing_adjustment=revised - plan['book_table']['landing'])
    return result

def predict_velocity(model, x, data, t):
    from mix.motion.gait.learned_gait import input_features
    from mix.motion.gait.trajectory_step_plan import feedback
    b, frames = x.shape[:2]
    condition, obj = model._build_object_condition(data)
    features = input_features(model, condition + obj, data)
    fixed_plan=data.get('_fixed_gait_plan')
    plan = predict(model, features, data) if fixed_plan is None else fixed_plan
    def instruction(p):
        values = descriptors(p)
        return values.detach() if getattr(model, 'v3_plan_authority_enabled', False) else values
    valid = data['frame_valid'].to(x)
    time = t[:, None, None].expand(b, frames, 1)
    h = model.sequence_pos_encoder(model.motion_embed(torch.cat((x, time), -1)) + condition
                                  + model.gait_plan_project(instruction(plan)) * valid[..., None])
    from mix.motion.gait import joint_sparse_plan
    if joint_sparse_plan.enabled(model):
        h = h + joint_sparse_plan.condition(model, plan) * valid[..., None]
    emb = model.time_mlp(t * model.num_timesteps)[:, None].expand(-1, frames, -1)
    split = max(1, len(model.blocks) // 2)
    for block in model.blocks[:split]:
        h = block(h, y=None, emb=emb, obj_features=obj, use_cross_attention=False)
    # A provisional x_hat gives the planner actual execution feedback without
    # another full backbone pass. Remaining blocks see the revised plan.
    if fixed_plan is None:
        with torch.no_grad():
            provisional = model._decode_motion(x.detach() - t[:, None, None] * model.out(h.detach()) * model.integration_strength,
                                                frame_valid=valid)
            observed = feedback(model, provisional, data, t)
        revised = predict(model, features, data, observed)
        revised = revise_landing(model, h, revised, valid)
    else:
        revised=fixed_plan
    h = h + model.gait_plan_project(instruction(revised)) * valid[..., None]
    if joint_sparse_plan.enabled(model):
        h = h + joint_sparse_plan.condition(model, revised) * valid[..., None]
    for block in model.blocks[split:]:
        h = block(h, y=None, emb=emb, obj_features=obj, use_cross_attention=False)
    velocity = model.out(h)
    residual = revised['execution_residual']
    out = velocity.clone()
    for i, j in enumerate(LEG_ROTATIONS):
        out[..., j*6:(j+1)*6] += residual[..., i*6:(i+1)*6]
    model.last_gait_plan = revised
    return out * model.integration_strength

def robust(error, scale):
    return F.smooth_l1_loss(error / scale, torch.zeros_like(error), beta=.5, reduction='none')

def mean(value, mask):
    mask = torch.broadcast_to(mask, value.shape)
    return (value * mask).sum() / mask.sum().clamp_min(1)

def foot_centers(world):
    return world[:, :, [60, 61, 62, 63, 64, 65]].reshape(*world.shape[:2], 2, 3, 3).mean(-2)

def stance_anchor_cost(feet, support, valid, reference=None):
    """World-fixed anchors per stance interval, automatically released in swing."""
    support = (support.detach() > .5) & (valid[..., None] > .5)
    previous = F.pad(support[:, :-1], (0, 0, 1, 0), value=False)
    starts = support & ~previous
    ids = torch.arange(feet.shape[1], device=feet.device)[None, :, None].expand_as(support)
    anchors = torch.where(starts, ids, torch.zeros_like(ids)).cummax(1).values
    ref = feet if reference is None else reference
    anchor = torch.gather(ref, 1, anchors[..., None].expand_as(feet)).detach()
    return robust(feet[..., [0, 2]] - anchor[..., [0, 2]], .03).mean(-1) * support

def geometry_terms(world, truth, sole, teacher_sole, valid, teacher, plan, rotation, target):
    """Dense leg targets + event-scoped contact; both standstill and swing legal."""
    feet, gtfeet = foot_centers(world), foot_centers(truth)
    support = teacher['state'][..., 0].detach()
    swing = (1-support).detach()
    pair = valid[:, 1:] * valid[:, :-1]
    stance_pair = support[:, 1:] * support[:, :-1] * pair[..., None]
    # Sole is minimum over actual foot mesh vertices. Heel excursion is NEVER
    # relabelled as sole clearance. Negative fitted GT heights are clipped.
    gt_height = teacher_sole.detach().clamp_min(0)
    tracking = mean(robust(sole - gt_height, .04), valid[..., None])
    agreement = mean(robust(sole - plan['height_target'], .04), valid[..., None])
    landing = mean(robust(F.relu(sole.abs()-.012), .03), support * valid[..., None])
    markers = world[:,:,[60,61,62,63,64,65],1].reshape(*valid.shape,2,3)
    gt_markers = truth[:,:,[60,61,62,63,64,65],1].reshape(*valid.shape,2,3)
    marker_target = gt_markers + (-teacher_sole.detach()).clamp_min(0)[...,None]
    planted_markers = mean(robust(markers-marker_target,.04).mean(-1),support*valid[...,None])
    descent = teacher['state'][..., 2].detach()
    # A foot that stays at 8cm during lowering is penalized in every frame.
    lowering = mean(robust(sole - teacher['height_target'].detach(), .04), descent * valid[..., None])
    slide = mean(robust((feet[:, 1:]-feet[:, :-1])[..., [0, 2]], .01).mean(-1), stance_pair)
    anchor = mean(stance_anchor_cost(feet, support, valid), support*valid[..., None])
    axes = yaw_axes(rotation)
    local = torch.einsum('btji,btnj->btni', axes, world-world[:, :, :1])
    gtlocal = torch.einsum('btji,btnj->btni', axes, truth-truth[:, :, :1])
    # Equal treatment of knee/ankle/toe/heel groups prevents many toe markers
    # from diluting the hip/knee articulation objective.
    chain = sum(mean(robust(local[:, :, ids]-gtlocal[:, :, ids], .08).mean((-1, -2)), valid)
                for ids in ([4,5], [7,8], [10,11], [60,61,63,64], [62,65])) / 5
    edges = ((1,4),(4,7),(7,10),(2,5),(5,8),(8,11))
    bones = torch.stack([F.normalize(local[:, :, v]-local[:, :, u], dim=-1) for u,v in edges], -2)
    gtbones = torch.stack([F.normalize(gtlocal[:, :, v]-gtlocal[:, :, u], dim=-1) for u,v in edges], -2)
    directions = mean(robust(bones-gtbones, .25).mean((-1,-2)), valid)
    velocity = mean(robust((local[:,1:, [4,5,7,8,10,11]]-local[:,:-1, [4,5,7,8,10,11]])
                           -(gtlocal[:,1:, [4,5,7,8,10,11]]-gtlocal[:,:-1, [4,5,7,8,10,11]]), .02).mean((-1,-2)), pair)
    # Immutable GT displacement: reducing generated root speed cannot pay
    # this loss. Follow the swing vector, rather than rewarding random motion.
    relative = feet-world[:, :, :1]
    gtrelative = gtfeet-truth[:, :, :1]
    swing_pair = torch.maximum(swing[:,1:], swing[:,:-1]) * pair[...,None]
    travel = mean(robust((relative[:,1:]-relative[:,:-1])-(gtrelative[:,1:]-gtrelative[:,:-1]), .02).mean(-1), swing_pair)
    heel = world[:,:,[62,65],1]
    toe = world[:,:,[60,61,63,64],1].reshape(*valid.shape,2,2)
    pitch = mean(robust(F.relu(toe-heel[...,None].detach()-.005), .025), valid[...,None,None])
    # At landing both feet need lateral room; no airborne projection ban.
    separation = local_xz(feet[:,:,0]-feet[:,:,1], axes)[...,0]
    landing_mask = (support.prod(-1) + descent.max(-1).values).clamp_max(1)*valid
    spacing = mean(robust(F.relu(.12-separation), .03), landing_mask)
    # Match high-frequency GT curvature, rather than penalizing all swing speed.
    accel = feet[:,2:]-2*feet[:,1:-1]+feet[:,:-2]
    gtaccel = gtfeet[:,2:]-2*gtfeet[:,1:-1]+gtfeet[:,:-2]
    jitter = mean(robust(accel-gtaccel, .02).mean((-1,-2)), valid[:,2:]*valid[:,1:-1]*valid[:,:-2])
    # Same-time support foot is authoritative. No stale pre-refine anchor.
    landing_error = world.sum()*0
    written_error = world.sum()*0
    count = 0
    for b in range(len(world)):
        for k in range(int(target['count'][b])):
            if target['censored'][b,k,1]:
                continue
            a = max(0, int(target['start'][b,k]))
            z = min(int(target['end'][b,k]), int(valid[b].sum())-1)
            side = int((target['first'][b]+k)%2)
            actual = local_xz(feet[b,z,side]-feet[b,z,1-side], axes[b,a])
            goal = target['landing'][b,k].detach()
            written = plan['book_table']['landing'][b,k]
            landing_error += robust(actual-goal,.10).mean()
            written_error += robust(actual-written,.10).mean()
            count += 1
    return dict(sole_tracking=tracking,plan_motion_agreement=agreement,actual_landing=landing,planted_markers=planted_markers,
                lowering=lowering,support_slide=slide,support_anchor=anchor,leg_chain=chain,
                bone_directions=directions,leg_velocity=velocity,non_glide=travel,
                toe_pitch=pitch,foot_spacing=spacing,leg_jitter=jitter,
                landing_position=landing_error/max(count,1),landing_plan_agreement=written_error/max(count,1))

WEIGHTS = dict(sole_tracking=2.,plan_motion_agreement=.2,actual_landing=1.,planted_markers=.5,lowering=.5,
               support_slide=.2,support_anchor=.2,leg_chain=2.,bone_directions=.5,
               leg_velocity=.5,non_glide=.5,toe_pitch=.1,foot_spacing=.5,leg_jitter=.05,
               landing_position=1.,landing_plan_agreement=.25,landing_adjustment=.1)

def losses(model, x, data, t, target_native):
    if getattr(model, 'v3_plan_authority_enabled', False):
        from mix.motion.gait.plan_authority import losses as authority_losses
        return authority_losses(model, x, data, t, target_native)
    from mix.motion.refinement.foot_landing_repair import leg_surface
    from mix.motion.gait.locomotion import world_points
    from mix.motion.gait.learned_gait import NAMES
    if '_event_book_target' not in data and 'event_target_count' in data:
        from mix.motion.gait.event_book_cache import KEYS
        data['_event_book_target'] = {k:data['event_target_'+k] for k in KEYS}
    if '_event_book_target' not in data:
        raise ValueError('v3 training/evaluation requires versioned cached event targets')
    target = data['_event_book_target']
    plan = model.last_gait_plan
    valid = data['frame_valid'].to(x)
    head = eb.supervision(plan['book'], plan, target, valid)
    native, sole = leg_surface(model, x, data)
    rotation = data['motion_frame'][...,:3,:3] @ model.rotations(x)[:,:,0].detach()
    teacher = eb.rasterize(eb.target_table(target), x.shape[1], valid)
    terms = geometry_terms(world_points(native,data),world_points(target_native.detach(),data),
                           sole,data['gt_sole_height'],valid,teacher,plan,rotation,target)
    terms['landing_adjustment'] = (plan['landing_adjustment']/.04).square().mean()
    result = {name+'_loss':x.sum()*0 for name in NAMES}
    # Maintain separate reporting for planning and actual generated geometry.
    result['gait_prediction_loss'] = eb.total_loss(head)
    result['gait_execution_loss'] = sum(WEIGHTS[k]*v for k,v in terms.items())
    result.update(step_event_prediction_loss=x.sum()*0,step_event_execution_loss=x.sum()*0,
                  step_planner_responsibility_loss=x.sum()*0)
    model.last_event_book_losses = {k:float(v.detach()) for k,v in {**head,**terms}.items()}
    model.last_v3_motion = x
    return result

def solver_terms(model, world, sole, data, reference_world, phase):
    """Same plan semantics during final refinement, including clipped events."""
    plan = model.last_gait_plan
    valid = data['frame_valid'].to(world)
    state = plan['state'].detach()
    feet = foot_centers(world)
    ref = foot_centers(reference_world.detach())
    support = state[...,0]
    cost = .5*stance_anchor_cost(feet,support,valid,ref).mean(-1)
    pair = valid[:,1:]*valid[:,:-1]
    slip = robust((feet[:,1:]-feet[:,:-1])[...,[0,2]],.01).mean(-1)
    cost[:,1:] += .2*(slip*support[:,1:]*support[:,:-1]).mean(-1)*pair
    from mix.motion.gait import bounded_stance
    if bounded_stance.enabled(model) and phase=='feet':
        # Replace old point-anchor/slip terms; do not stack conflicting anchors.
        cost = bounded_stance.solver_cost(model,world,reference_world,valid)
    from mix.motion.refinement.foot_execution_repair import enabled as repair_enabled, solver_cost
    repairing = repair_enabled(model)
    if repairing:
        ground = torch.as_tensor(data.get('ground_height',model.ground_height),device=world.device,dtype=world.dtype)
        if ground.ndim == 1:
            ground = ground[:,None]
        ground = torch.broadcast_to(ground,valid.shape)
        heights = world[:,:,[60,61,62,63,64,65],1].reshape(*valid.shape,2,3)-ground[...,None,None]
        cost = cost + solver_cost(model,heights,sole,state,phase)
    if phase != 'feet':
        return cost*valid
    height_weight = 2.
    if repairing:
        swing_weight = model.v3_plan_authority_settings.get('solver_swing_tracking_weight',2.)
        height_weight = 2.+(swing_weight-2.)*(1-support)
    from mix.motion.gait.phase_clearance import enabled as band_enabled
    if band_enabled(model):
        from mix.motion.gait.phase_clearance import cost as clearance_cost
        height_error=clearance_cost(sole,plan,model.v3_plan_authority_settings.get('clearance_allowance_m',.03),
                                   model.v3_plan_authority_settings.get('clearance_deficit_scale_m',.02))
        height_error=height_error*(1-support)+robust(sole,.04)*support
        cost += (height_weight*height_error).mean(-1)
        # A per-event deficit also reaches the actual peak frame in inference.
        table=plan['book_table']
        for b in range(len(sole)):
            for k in range(int(table['count'][b])):
                p=float(table['peak'][b,k]);s=int(table['side'][b,k])
                if 0<=p<int(valid[b].sum()):
                    t=int(round(p));t=min(t,sole.shape[1]-1)
                    cost[b,t]+=2.*robust(F.relu(table['height'][b,k].detach()-sole[b,t,s]),
                                        model.v3_plan_authority_settings.get('apex_deficit_scale_m',.01))
    else:
        cost += (height_weight*robust(sole-plan['height_target'].detach(),.04)).mean(-1)
    markers=world[:,:,[60,61,62,63,64,65],1].reshape(*valid.shape,2,3)
    ground=torch.as_tensor(data.get('ground_height',model.ground_height),device=world.device,dtype=world.dtype)
    if ground.ndim==1:ground=ground[:,None]
    ground=torch.broadcast_to(ground,valid.shape)
    markers=markers-ground[...,None,None]
    baseline=world.new_tensor([.005,.005,.015])
    if not repairing:
        cost += .5*(robust(F.relu(markers-baseline-.01),.03).mean(-1)*support).mean(-1)
        cost += .1*robust(F.relu(markers[...,:2]-markers[...,2:3].detach()-.005),.025).mean((-1,-2))
    axes = yaw_axes(model.last_motion_plan['rotation'])
    separation = local_xz(feet[:,:,0]-feet[:,:,1],axes)[...,0]
    landing_mask = (support.prod(-1)+state[...,2].max(-1).values).clamp_max(1)
    cost += .5*robust(F.relu(option(model,'landing_width_m',.12)-separation),.03)*landing_mask
    table = plan['book_table']
    from mix.motion.gait import landing_target
    goals = (landing_target.event_goals(ref,plan,model.last_motion_plan['rotation'],valid,
             model.last_motion_plan.get('position'),model.v3_plan_authority_settings)
             if landing_target.enabled(model) else None)
    for b in range(len(world)):
        n = int(valid[b].sum())
        for k in range(int(table['count'][b])):
            a = max(0,min(n-1,int(table['start'][b,k])))
            end = float(table['end'][b,k])
            if end < 0 or float(table['start'][b,k]) >= n:
                continue
            # Height tracking above covers partial end events too. Position
            # is only required once touchdown is actually due in this clip.
            if end > n-1:
                continue
            z = max(0,min(n-1,int(round(end))))
            side = int(table['side'][b,k])
            if goals is None:
                actual = local_xz(feet[b,z,side]-feet[b,z,1-side],axes[b,a])
                cost[b,z] += robust(actual-table['landing'][b,k].detach(),.08).mean()
            else:
                cost[b,z] += landing_target.region_cost(feet[b,z,side],goals[b,k],
                                                        landing_target.radius(model))
    return cost*valid
