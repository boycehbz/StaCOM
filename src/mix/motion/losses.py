import torch

from model.motion import actor_view, observed_plans

from mix.motion.pair.training_schedule import branches

from mix.motion.pair.coupled_generation import gt_condition

from mix.motion.pair.training_compute import budget as rollout_budget

PAIR_ONLY = frozenset(('planner_pair', 'v5_pair_collision_loss',
    'v5_pair_heading_loss', 'double_relative_loss', 'double_collision_loss',
    'posture_body_pair_collision_loss', 'raw23_pair_collision_loss'))

DIRECT = frozenset('''flow_loss pose_l1_loss planner_count planner_first planner_side
planner_time planner_terminal planner_root planner_velocity planner_movement_state
planner_contact_state planner_stop_velocity planner_stop_displacement planner_rotation
planner_pair planner_landing planner_event_root planner_root_correction
planner_joint_landing planner_stride planner_height
v5_root_loss v5_plan_loss v5_reach_loss v5_plan_reach_loss v5_support_loss
v5_landing_loss v5_agreement_loss v5_pair_collision_loss v5_pair_heading_loss
v5_workspace_loss v5_object_heading_loss v5_leg_local_loss v5_leg_limit_loss
v5_stance_orientation_loss v5_dynamics_loss foot_local_pose_loss foot_local_limit_loss
foot_local_velocity_loss v10_absolute_floor_loss v10_sole_tracking_loss
double_relative_loss double_collision_loss v10_native_joint_loss
raw22_root_velocity_loss raw22_root_acceleration_loss raw22_root_plan_velocity_loss
raw22_contact_slip_loss raw22_chain_direction_loss raw22_bend_plane_loss
raw22_joint_rotation_loss raw22_joint_velocity_loss raw22_joint_acceleration_loss
raw22_root_foot_loss raw22_foot_velocity_loss v10_contact_loss root_workspace_v34_loss
v10_object_loss v10_temporal_loss posture_rotation_unit_loss posture_rotation_orth_loss
posture_root_rotation_loss posture_body_rotation_loss posture_torso_coordination_loss
posture_joint_envelope_loss posture_world_upright_loss posture_world_torso_loss
posture_root_turn_loss posture_plan_geometry_loss posture_body_angular_velocity_loss
posture_body_angular_acceleration_loss posture_bend_coordination_loss
posture_body_self_collision_loss posture_body_pair_collision_loss
posture_arm_prior_loss posture_arm_chain_loss posture_arm_velocity_loss'''.split())

PRED = frozenset('''v10_contact_loss raw23_contact_slip_loss raw23_reach_loss
raw23_root_dynamics_loss raw23_body_dynamics_loss raw23_pose_envelope_loss
raw23_foot_limit_loss raw23_arm_prior_loss raw23_rotation_geometry_loss
raw23_self_collision_loss raw23_pair_collision_loss raw23_floor_loss
raw23_floating_loss raw23_support_loss raw23_landing_loss raw23_object_loss
root_workspace_v34_loss raw23_angular_excess_loss raw35_stance_anchor_loss
raw35_stance_slide_loss raw35_sole_plan_loss raw35_sole_teacher_loss
raw35_foot_pose_loss raw35_foot_velocity_loss raw35_leg_local_loss
raw35_leg_limit_loss raw35_stance_orientation_loss raw35_torso_pose_loss
raw35_bend_coordination_loss raw35_torso_velocity_loss raw35_torso_acceleration_loss'''.split())

ROLLOUT = DIRECT - {'flow_loss', 'pose_l1_loss'} - {k for k in DIRECT if k.startswith('planner_')}

def verify_inventory(losses, kind):
    expected = {'direct': DIRECT, 'gt_rollout': ROLLOUT, 'pred_rollout': PRED}[kind]
    if set(losses) != expected:
        raise RuntimeError('Incomplete MIX constraint inventory: ' + str(dict(
            branch=kind, missing=sorted(expected-set(losses)), unknown=sorted(set(losses)-expected))))

def omit_unobserved_pair(losses, motion, kind):
    verify_inventory(losses, kind)
    zero = motion.sum() * 0
    return {name: zero if name in PAIR_ONLY else value for name, value in losses.items()}

def supervised(model, data, actor):
    from mix.motion.pair import planner
    from mix.motion.pair.forward_contact import body_losses
    from mix.motion.objectives.posture_constraints import losses as posture_losses
    target = model._encode_motion(data).detach()
    normalized = (target-model.global_mean)/model.global_std
    time = torch.rand(len(target), device=target.device)
    noise = torch.randn_like(normalized)
    bridge = (1-(1-model.sigma_min)*time[:, None, None])*normalized + time[:, None, None]*noise
    velocity = model._predict_velocity(bridge, data, time)
    desired = noise-(1-model.sigma_min)*normalized
    decoded = model._decode_motion(bridge-time[:, None, None]*velocity, frame_valid=data['frame_valid'])
    motion, truth, observed = actor_view(decoded, actor), actor_view(target, actor), actor_view(data, actor)
    if model.last_raw_foot_motion is not decoded:
        raise RuntimeError('MIX training requires unprojected raw decoding')
    # Preserve one graph node for the contact-vs-arm gradient guard. Separate
    # gathers of the same raw tensor would be siblings, not differentiable
    # through one another, despite identical numerical values.
    raw = motion
    v, goal = actor_view(velocity, actor), actor_view(desired, actor)
    valid = observed['frame_valid'][..., None]
    out = {'flow_loss': model.flow_loss_weight*((v-goal).square()*valid).sum()/(valid.sum()*v.shape[-1]).clamp_min(1),
        'pose_l1_loss': model.l1_loss_weight*((motion[..., :325]-truth[..., :325]).abs()*valid).sum()/(valid.sum()*325).clamp_min(1)}
    with observed_plans(model, actor):
        out.update({'planner_'+k: value for k, value in planner.losses(model, observed).items()})
        out.update(body_losses(model, motion, raw, observed, truth))
        out.update(posture_losses(model, motion, raw, observed))
    return omit_unobserved_pair(out, motion, 'direct'), motion, observed

def generated(model, data, actor, pred=False):
    from mix.motion.pair.forward_contact import body_losses
    from mix.motion.objectives.posture_constraints import losses as posture_losses
    from mix.motion.pair.coupled_generation import pred_losses
    from mix.motion.checkpoint_io import inference
    source = inference(data) if pred else data
    steps, gradients = rollout_budget(model)
    batch, frames = data['frame_valid'].shape
    x = torch.randn(batch, frames, model.input_feats, device=data['frame_valid'].device)
    for i in range(steps):
        with torch.set_grad_enabled(i >= steps-gradients):
            x = x-model._predict_velocity(x, source, x.new_full((batch,), 1-i/steps))/steps
    decoded = model._decode_motion(x, frame_valid=data['frame_valid'])
    motion, observed = actor_view(decoded, actor), actor_view(data, actor)
    if model.last_raw_foot_motion is not decoded:
        raise RuntimeError('MIX training requires unprojected raw decoding')
    raw = motion
    with observed_plans(model, actor):
        if pred:
            out = pred_losses(model, motion, observed)
        else:
            out = body_losses(model, motion, raw, observed, model._encode_motion(observed).detach())
            out.update(posture_losses(model, motion, raw, observed))
    return omit_unobserved_pair(out, motion, 'pred_rollout' if pred else 'gt_rollout'), motion, observed

def backward_branch(model, amp, budget, losses, motion, observed, epoch, weight, pred):
    if pred:
        base, metrics = sum(losses.values()), {}
    else:
        from mix.motion.pair.arm_contact_training import protected_base
        from mix.motion.objectives.raw_constraints import contact_targets
        base, metrics = protected_base(losses, motion, contact_targets(observed), model.arm_contact_guard_scope)
    # Exactly one observed actor enters real/fake clips and counterexamples.
    one = actor_view(observed, 0, duplicate=False)
    real, fake, ids = amp.prepare(model, motion[:1], one)
    discriminator = amp.discriminator_step(real, fake)
    adversarial = amp.generator_loss(fake, epoch)*weight
    cost = base*weight
    if not torch.isfinite(cost+adversarial):
        raise RuntimeError('Nonfinite MIX OMOMO objective')
    gradients = budget.backward(model, cost, adversarial)
    logged = {k: float(v.detach()) for k, v in losses.items()}
    logged.update(metrics)
    logged.update({'amp_'+k: v for k, v in discriminator.items()})
    logged.update(amp_loss=float(adversarial.detach()), amp_clips=len(ids),
                  amp_clip_frames=amp.length, **gradients)
    return logged

def update(model, amp, budget, optimizer, data, epoch, source_step, actor):
    """Actor is None for CORE4D, or rotating 0/1 for a real OMOMO record."""
    with model.observed_actor(actor):
        if actor is None:
            from mix.motion.pair_update import update as core_update
            return core_update(model, amp, budget, optimizer, data, epoch, source_step)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        active = branches(source_step, model.training_schedule_v26)
        logged = {}
        for kind in ('supervised', 'gt_rollout', 'pred_rollout'):
            if not active[kind]:
                continue
            pred = kind == 'pred_rollout'
            source = data if pred else gt_condition(data)
            result = supervised(model, source, actor) if kind == 'supervised' else generated(model, source, actor, pred)
            values = backward_branch(model, amp, budget, *result, epoch,
                1. if kind == 'supervised' else .5, pred)
            prefix = '' if kind == 'supervised' else 'pred_' if pred else 'gt_rollout_'
            logged.update({prefix+k: v for k, v in values.items()})
        params = [p for p in model.parameters() if p.requires_grad]
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        watch = ('out.linear.weight', 'plan_head.weight', 'root_residual_v23.weight',
                 'event_book_head.events.weight', 'root_state_correction.weight', 'joint_sparse_spatial.weight')
        gradients = {n: float(p.grad.norm()) if p.grad is not None else 0.
                     for n, p in model.named_parameters() if n in watch}
        optimizer.step()
        model.last_training_motion = None
        logged.update({'schedule_'+k: int(v) for k, v in active.items()})
        logged.update(mix_observed_actor=actor, mix_real_actors=1)
        return logged, float(norm), gradients
