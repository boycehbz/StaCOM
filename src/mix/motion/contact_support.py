"""MIX-only contact feedback, support objectives and endpoint sampling guidance.

Training is unguided. Guidance changes generated clean endpoints inside Flow
integration and is reported separately from learned-model output. No GT motion
or GT support labels are read during inference.
"""
from mix.paths import rebase
from contextlib import nullcontext
from types import SimpleNamespace
import math

import torch
from torch import nn
from torch.nn import functional as F

from model.motion import ContactSupportModel, SETTINGS, actor_view, observed_plans
from mix.motion.guidance import sample
from mix.motion.losses import verify_inventory, PAIR_ONLY
from mix.motion.shape import neutralize_shape, shape_identity_loss, apply_identity
from mix.motion.objectives.raw_constraints import (
    contact_targets, contact_geometry, reduce_channels, robust)
from utils.foot_geometry import raw_rotations
from utils.hand_geometry import SparseHandDecoder
from utils.rotation_conversions import axis_angle_to_matrix, matrix_to_rotation_6d

VERSION = 'mix_contact_support_v2'
def load_model(saved, device='cuda:0', training=False):
    from utils.body import HandSMPLXModel
    from mix.motion.objectives.training_collision import configure_model
    from mix.training_metadata import unpack_checkpoint
    saved = unpack_checkpoint(saved)
    cfg = SimpleNamespace(**rebase(saved['model_config']))
    cfg.checkpoint_buffers = {k: v for k, v in saved['model_state_dict'].items()
                              if k in ('global_mean', 'global_std') or k.startswith('posture_prior_')}
    cfg.embedded_arm_prior = saved.get('arm_prior')
    cfg.mix_v2 = dict(SETTINGS, **getattr(cfg, 'mix_v2', {}))
    cfg.sampling_use_contact_guidance = True
    cfg.sampling_use_support_guidance = True
    cfg.arm_contact_guard_scope = 'expanded_v22'
    cfg.repair_v11_enabled = False
    body = HandSMPLXModel(device, cfg.smpl_model_path,
                          halpe_regressor=saved['model_state_dict']['smpl.halpe_regressor'])
    model = ContactSupportModel(smpl_model=body,
        frame_length=cfg.frame_length, config=cfg).to(device)
    configure_model(model, cfg)
    if getattr(cfg, 'relative_stance_enabled', False):
        from mix.motion.relative_stance import RelativeStance
        model.relative_stance = RelativeStance().to(device)
        model.relative_stance_endpoint = bool(getattr(cfg, 'relative_stance_endpoint', False))
    loaded = model.load_state_dict(saved['model_state_dict'], strict=False)
    expected = {k for k in model.state_dict() if k.startswith('hand_feedback_v2.')}
    if not set(loaded.missing_keys) <= expected or loaded.unexpected_keys:
        raise RuntimeError(str(loaded))
    if loaded.missing_keys and set(loaded.missing_keys) != expected:
        raise RuntimeError('Partially missing feedback head')
    model.gt_gait_template_bank = saved['gait_template_bank']
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(training and not name.startswith('smpl.'))
    model.event_book_head.side_residual.requires_grad_(False)
    model.train(training)
    return model, cfg


def teacher_stance(data):
    """Use cached recorded swing events, never elevated sole height as stance."""
    valid = data['frame_valid']
    clock = torch.arange(valid.shape[1], device=valid.device)[None, :, None]
    events = torch.arange(data['event_target_start'].shape[-1], device=valid.device)[None]
    exists = events < data['event_target_count'][:, None]
    swing = ((clock > data['event_target_start'][:, None]) &
             (clock < data['event_target_end'][:, None]) & exists[:, None])
    side = data['event_target_side']
    return torch.stack([~(swing & (side[:, None] == h)).any(-1)
                        for h in (0, 1)], -1).to(valid) * valid[..., None]


def training_view(data):
    """Change only height targets in a derived view; original cache is immutable.

    Swing targets retain lift above each foot's recorded support baseline.
    Pose, root, sparse-event timing, contact points and masks are untouched.
    """
    stance = teacher_stance(data)
    old = data['gt_sole_height'].detach()
    baseline = torch.zeros_like(old[:, :1])
    for b in range(len(old)):
        for h in (0, 1):
            values = old[b, :, h][stance[b, :, h] > .5]
            if len(values):
                baseline[b, 0, h] = values.median().clamp_min(0)
    target = (old-baseline).clamp_min(.002)
    target = torch.where(stance > .5, torch.full_like(target, .002), target)
    return dict(data, gt_sole_height=target, v2_teacher_stance=stance)


def surface_decoder(model):
    # Cached as a plain attribute, not model state: all geometry is immutable
    # and reconstructed from the same SMPL-X asset when loading a checkpoint.
    need_body = getattr(model,'feasible_training_v49',False) or getattr(model,'feasible_guidance_v49',False)
    lower_body = getattr(model, 'lower_body_collision_v52', False)
    if '_surface_v2' in model.__dict__:
        cached=model.__dict__['_surface_v2']
        if hasattr(cached,'body_surface') == need_body and getattr(cached, 'lower_body_v52', False) == lower_body:
            return cached
    decoder = SparseHandDecoder(model.smpl.model).to(model.global_mean.device)
    old_ids = decoder.ids
    foot_markers = model.smpl.model.vertex_joint_selector.extra_joints_idxs[5:11]
    extra = torch.unique(torch.cat((model.left_foot_vertices, model.right_foot_vertices, foot_markers)))
    if need_body:
        from mix.motion.objectives.object_penetration import body_region_indices
        if lower_body:
            from mix.motion.lower_body_collision import surface_indices
            body_ids, body_groups = surface_indices(model.smpl.model)
        else:
            body_ids,groups=body_region_indices(model.smpl.model,64,.10,extended=False)
            body_ids=body_ids[groups<3]
            assert len(body_ids)==192
        extra=torch.unique(torch.cat((extra,body_ids)))
    extra = extra[~torch.isin(extra, old_ids)]
    ids = torch.cat((old_ids, extra)); body = model.smpl.model
    decoder.ids = ids
    decoder.template = body.v_template[ids]
    decoder.dirs = torch.cat((body.shapedirs, body.expr_dirs), -1)[ids]
    decoder.pose_dirs = body.posedirs.reshape(body.posedirs.shape[0], -1, 3)[:, ids].flatten(1)
    decoder.weights = body.lbs_weights[ids]
    lookup = torch.full((len(body.v_template),), -1, device=ids.device, dtype=torch.long)
    lookup[ids] = torch.arange(len(ids), device=ids.device)
    decoder.register_buffer('left_sole', lookup[model.left_foot_vertices], persistent=False)
    decoder.register_buffer('right_sole', lookup[model.right_foot_vertices], persistent=False)
    decoder.register_buffer('foot_markers', lookup[foot_markers], persistent=False)
    if need_body:
        decoder.register_buffer('body_surface', lookup[body_ids], persistent=False)
        if lower_body:
            decoder.register_buffer('body_groups_v52', body_groups, persistent=False)
    decoder.lower_body_v52 = lower_body
    decoder.requires_grad_(False)
    model.__dict__['_surface_v2'] = decoder
    return decoder


def geometry(model, motion, data):
    from mix.motion.gait.locomotion import world_points
    decoder = surface_decoder(model)
    fixed = torch.cat((motion[..., :312], motion[..., 312:322].detach(), motion[..., 322:]), -1)
    vertices, native = decoder(model.smpl, fixed)
    palm = decoder.palms(vertices)
    floor = torch.as_tensor(data.get('ground_height', model.ground_height), device=motion.device, dtype=motion.dtype)
    if floor.ndim == 1:
        floor = floor[:, None]
    world = world_points(native, data)
    heights = torch.stack([world_points(vertices[:, :, ids], data)[..., 1].amin(-1)
                           for ids in (decoder.left_sole, decoder.right_sole)], -1)
    markers = world_points(vertices[:, :, decoder.foot_markers], data).reshape(*motion.shape[:2], 2, 3, 3)
    result=dict(palm=palm, world=world, sole=heights-floor[..., None], foot_markers=markers)
    if getattr(model,'foot_clearance_v54',False):
        from mix.motion.foot_clearance import foot_volumes,foot_boxes
        result['foot_volume_v54']=foot_volumes(markers)
        result['foot_box_v54']=foot_boxes(model,markers)
    if getattr(model, 'volume_collision_v53', False):
        result['volume_collision_v53']=True
        if not hasattr(model,'_volume_radii_v53'):
            from mix.motion.volume_collision import calibrated_radii
            model._volume_radii_v53=calibrated_radii(model)
        result['volume_radii_v53']=model._volume_radii_v53
    if hasattr(decoder,'body_surface'):
        result['body_points']=vertices[:,:,decoder.body_surface]
        if hasattr(decoder, 'body_groups_v52'):
            result['body_groups_v52'] = decoder.body_groups_v52
    return result


def added_losses(model, motion, data, pred, kind=None):
    state = geometry(model, motion, data)
    valid = data['frame_valid']
    repair_target = None
    if getattr(model, 'repair_v49_enabled', False):
        from mix.motion.repair import execution_targets
        repair_target = execution_targets(model.last_gait_plan, data)
        stance = repair_target['stance'] if pred else repair_target['agreement']
        if not pred:
            # Flow/GT-pose branches retain recorded lift values, but exclude
            # frames whose condition says support. Pred rollout learns its
            # own matched clock without an incompatible GT ground target.
            repair_target['height'] = repair_target['teacher']['height']
            repair_target['swing'] = ((1-data['v2_teacher_stance'])
                *(1-repair_target['stance'])*valid[..., None])
        model.last_clock_repair_v49 = dict(
            branch=kind, matched_events=len(repair_target['matched']),
            predicted_swing_gt_stance=repair_target['predicted_swing_gt_stance'],
            contradictory_ground_frames=int(((stance > .5)
                &(repair_target['stance'] < .5)).sum()))
    elif pred and not getattr(model, 'support_training_v3_enabled', False):
        stance = (model.last_gait_plan['state'].detach().argmax(-1) == 0).to(valid) * valid[..., None]
    else:
        stance = data['v2_teacher_stance']
    settings = model.mix_v2
    # Keep the full legacy contact geometry/normal/slip losses; add an explicit
    # near-target objective with a 5cm dead zone, so natural poses have room.
    condition = contact_targets(data)
    active = condition['contact_valid'].reshape(*valid.shape, 2) * valid[..., None]
    target = condition['contact_points'].reshape(*valid.shape, 2, 3)
    distance = (state['palm']-target).norm(dim=-1)
    contact = settings['contact_weight'] * reduce_channels(
        robust(F.relu(distance-settings['contact_radius_m'])/settings['contact_scale_m']), active)
    ground = settings['support_weight'] * reduce_channels(
        robust((state['sole']-settings['support_target_m'])/settings['support_scale_m']), stance)
    # Grounding is not just a symmetric height target: feet below the floor
    # need an independent barrier during both stance and swing.
    floor = settings['floor_weight'] * reduce_channels(
        robust(F.relu(-state['sole'])/.01), valid)
    ankles = state['world'][:, :, [7, 8]]
    pair = stance[:, 1:]*stance[:, :-1]
    slip = reduce_channels(robust(torch.diff(ankles, dim=1).norm(dim=-1)/.01), pair)
    losses = dict(v2_contact_execution_loss=contact, v2_support_ground_loss=ground,
                v2_support_stationary_loss=2*slip, v2_floor_penetration_loss=floor)
    if getattr(model, 'support_training_v3_enabled', False):
        if repair_target is not None:
            from mix.motion.repair import support_losses
            losses.update(support_losses(state, data, repair_target))
            if getattr(model, 'repair_v49_event_arc', False) and kind in ('gt_rollout','pred_rollout'):
                from mix.motion.repair import event_arc_loss
                losses['v49_swing_arc_loss'] = event_arc_loss(state, data, repair_target, pred)
        elif getattr(model, 'shared_plan_v50_enabled', False):
            from mix.motion.shared_plan import execution_losses
            losses.update(execution_losses(state, model.last_gait_plan, valid))
        else:
            from mix.motion.support_training import support_losses
            losses.update(support_losses(state,data))
    # Idle/foot-plane teachers apply only where both clocks agree on support.
    # Root, torso, contact, AMP and collision targets keep the original data.
    auxiliary_data = (dict(data, v2_teacher_stance=repair_target['agreement'])
                      if repair_target is not None else data)
    if getattr(model, 'stability_v4_enabled', False):
        from mix.motion.stability import training_losses
        losses.update(training_losses(model,motion,state,auxiliary_data))
    if getattr(model, 'idle_support_stability_v42', False):
        from mix.motion.idle_stability import training_losses
        losses.update(training_losses(model, motion, state, auxiliary_data))
    if getattr(model, 'foot_gait_v44_enabled', False):
        from mix.motion.foot_gait import losses as foot_gait_losses
        losses.update(foot_gait_losses(model, motion, state, auxiliary_data))
    if getattr(model, 'foot_stability_v47_enabled', False):
        from mix.motion.foot_stability import losses as foot_stability_losses
        losses.update(foot_stability_losses(model, motion, state, auxiliary_data))
    if getattr(model, 'support_pose_training_v51', False):
        from mix.motion.support_pose_training import training_losses
        losses.update(training_losses(model, state, data))
    prior = getattr(model, 'task_transfer_prior_v43', None)
    if prior is not None and model.mix_actor is None and kind in ('gt_rollout', 'pred_rollout'):
        losses['v43_task_clip_transfer_loss'] = prior.loss(state['world'], data)
    if getattr(model, 'drift_training_v49', False):
        from mix.motion.drift_training import losses as drift_losses
        losses.update(drift_losses(model, state, data, repair_target))
    if getattr(model,'feasible_training_v49',False):
        from mix.motion.feasible import training_losses
        losses.update(training_losses(model,state,data,repair_target))
        # The full-run losses above replace the old agreement-only segment
        # penalties. Preserve planner teaching, avoid counting both versions.
        for key in ('v49_support_segment_loss','v49_root_support_loss'):
            if key in losses:losses[key]=motion.new_zeros(())
        model.last_feasible_state_v49=state
    if pred and getattr(model, 'leg_progress_v61', False):
        from mix.motion.leg_progress import rollout_losses
        losses.update(rollout_losses(model,motion,state,data))
    if pred and hasattr(model, 'relative_stance'):
        from mix.motion.relative_stance import training_loss
        losses['relative_stance_loss'] = training_loss(model, state, data)
    return losses


def _view(value, actor):
    return value if actor is None else actor_view(value, actor)


def branch(model, data, actor, kind):
    if getattr(model, 'repair_v49_condition_clock', False):
        from mix.motion.repair import branch_clock
        with branch_clock(model, training_view(data), kind):
            return _branch(model, data, actor, kind)
    if not getattr(model, 'shared_plan_v50_enabled', False):
        return _branch(model, data, actor, kind)
    from mix.motion.shared_plan import lifecycle, teacher
    with lifecycle(model, teacher(training_view(data))):
        return _branch(model, data, actor, kind)


def _branch(model, data, actor, kind):
    from mix.motion.pair import planner
    from mix.motion.pair.forward_contact import body_losses
    from mix.motion.objectives.posture_constraints import losses as posture_losses
    from mix.motion.pair.coupled_generation import pred_losses, gt_condition
    from mix.motion.checkpoint_io import inference
    from mix.motion.pair.training_compute import budget
    pred = kind == 'pred_rollout'
    data = training_view(data)
    source = inference(data) if pred else gt_condition(data)
    valid = data['frame_valid']
    if getattr(model, 'canonical_neutral_shape', False):
        from mix.motion.shape import identity
        source = dict(source, mix_shape_identity_v48=identity(data['betas'], valid))
    direct = kind == 'direct'
    if direct:
        target = model._encode_motion(data).detach()
        normalized = (target-model.global_mean)/model.global_std
        time = torch.rand(len(target), device=target.device)
        noise = torch.randn_like(normalized)
        x = (1-(1-model.sigma_min)*time[:, None, None])*normalized + time[:, None, None]*noise
        velocity = model._predict_velocity(x, source, time)
        decoded = model._decode_motion(x-time[:, None, None]*velocity, frame_valid=valid)
        desired = noise-(1-model.sigma_min)*normalized
    else:
        steps, gradients = budget(model)
        x = torch.randn(*valid.shape, model.input_feats, device=valid.device)
        for i in range(steps):
            with torch.set_grad_enabled(i >= steps-gradients):
                x = x-model._predict_velocity(x, source, x.new_full((len(x),), 1-i/steps))/steps
        decoded = model._decode_motion(x, frame_valid=valid)
    motion, observed = _view(decoded, actor), _view(data if pred else source, actor)
    with observed_plans(model, actor) if actor is not None else nullcontext():
        if pred:
            losses = pred_losses(model, motion, observed)
        else:
            truth = model._encode_motion(observed).detach()
            losses = body_losses(model, motion, motion, observed, truth)
            losses.update(posture_losses(model, motion, motion, observed))
            if direct:
                v, goal = _view(velocity, actor), _view(desired, actor)
                mask = observed['frame_valid'][..., None]
                losses['flow_loss'] = model.flow_loss_weight*((v-goal).square()*mask).sum()/(mask.sum()*v.shape[-1]).clamp_min(1)
                losses['pose_l1_loss'] = model.l1_loss_weight*((motion[..., :325]-truth[..., :325]).abs()*mask).sum()/(mask.sum()*325).clamp_min(1)
                execution = model.last_gait_plan
                try:
                    if getattr(model, 'repair_v49_condition_clock', False):
                        model.last_gait_plan = model.last_proposed_plan_v49
                    if getattr(model, 'shared_plan_v50_enabled', False):
                        model.last_gait_plan = model.last_proposed_plan_v50
                    losses.update({'planner_'+k: v for k, v in planner.losses(model, observed).items()})
                finally:
                    model.last_gait_plan = execution
        verify_inventory(losses, kind)
        from mix.motion.support_loss_policy import apply
        losses = apply(losses, kind, getattr(model, 'disable_legacy_predicted_support_losses', False))
        if actor is not None:
            losses = {k: motion.sum()*0 if k in PAIR_ONLY else v for k, v in losses.items()}
        losses.update(added_losses(model, motion, observed, pred, kind))
        if getattr(model,'feasible_training_v49',False):
            from mix.motion.feasible import protect_contact
            model.last_feasible_guard_v49=protect_contact(losses,motion,model.last_feasible_state_v49,observed)
            del model.last_feasible_state_v49
        if getattr(model, 'shape_identity_loss_enabled', False):
            raw_shape = _view(model.last_shape_prediction_v48, actor)
            losses['v48_shape_identity_loss'] = shape_identity_loss(
                raw_shape, observed['betas'], observed['frame_valid'])
        if 'v43_task_clip_transfer_loss' in losses and pred:
            from mix.motion.task_transfer import RELAX
            coverage = model.task_transfer_prior_v43.last['coverage']
            # Only exact CORE torso/leg copying is relaxed, at most 25%.
            # Contact, floor, support, collision, limits and planner are intact.
            for name in RELAX:
                losses[name] = losses[name] * (1-.25*coverage)
    return losses, motion, observed


def update(model, amp, budget, optimizer, data, epoch, step, actor):
    from mix.motion.pair.training_schedule import branches
    from mix.motion.pair.arm_contact_training import protected_base
    model.train(); optimizer.zero_grad(set_to_none=True)
    schedule = branches(step, model.training_schedule_v26)
    logged = {}
    with model.observed_actor(actor):
        for kind, key in [('direct', 'supervised'), ('gt_rollout', 'gt_rollout'), ('pred_rollout', 'pred_rollout')]:
            if not schedule[key]:
                continue
            losses, motion, observed = branch(model, data, actor, kind)
            if kind == 'pred_rollout':
                base, guard = sum(losses.values()), {}
            else:
                # Protect the strengthened contact term, not only its legacy
                # component, against conflicting pose-reference gradients.
                combined = dict(losses)
                combined['v10_contact_loss'] = losses['v10_contact_loss'] + combined.pop('v2_contact_execution_loss')
                base, guard = protected_base(combined, motion, contact_targets(observed), 'expanded_v22')
            real_data = observed if actor is None else actor_view(observed, 0, duplicate=False)
            real, fake, ids = amp.prepare(model, motion if actor is None else motion[:1], real_data)
            dm = amp.discriminator_step(real, fake)
            weight = 1. if kind == 'direct' else .5
            adversarial = amp.generator_loss(fake, epoch)*weight
            cost = base*weight
            if not torch.isfinite(cost+adversarial):
                raise RuntimeError('Nonfinite V2 objective')
            gm = budget.backward(model, cost, adversarial)
            prefix = '' if kind == 'direct' else kind+'_'
            logged.update({prefix+k: float(v.detach()) for k, v in losses.items()})
            logged.update({prefix+k: v for k, v in guard.items()})
            logged.update({prefix+'amp_'+k: v for k, v in dm.items()})
            logged.update({prefix+k: v for k, v in gm.items()})
            logged[prefix+'amp_clips'] = len(ids)
            if 'v43_task_clip_transfer_loss' in losses:
                report = model.task_transfer_prior_v43.last
                for name in ('eligible_clips', 'matched_clips', 'coverage'):
                    logged[prefix+'v43_'+name] = report[name]
    parameters = [p for p in model.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
    optimizer.step(); model.last_training_motion = None
    logged.update({'schedule_'+k: int(v) for k, v in schedule.items()})
    return logged, float(norm)
