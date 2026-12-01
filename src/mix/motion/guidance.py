"""Contact, support and landing guidance during flow sampling."""
from contextlib import nullcontext
import math
import torch
import torch.nn.functional as F
from model.motion import GUIDED_JOINTS, smooth_correction
from mix.motion.shape import apply_identity
from mix.motion.objectives.raw_constraints import robust, reduce_channels
from utils.foot_geometry import raw_rotations
from utils.rotation_conversions import axis_angle_to_matrix, matrix_to_rotation_6d

def _apply_correction(reference, angles, translation, joints=GUIDED_JOINTS):
    rotations = raw_rotations(reference)
    corrected = rotations[:, :, list(joints)] @ axis_angle_to_matrix(angles)
    six = reference[..., :312].reshape(*reference.shape[:2], 52, 6).clone()
    six[:, :, list(joints)] = matrix_to_rotation_6d(corrected)
    return torch.cat((six.flatten(-2), reference[..., 312:322],
                      reference[..., 322:325]+translation, reference[..., 325:]), -1)


def guided_angles(angles, active, valid, guided_joints=GUIDED_JOINTS):
    result = angles.clone()
    for h, joints in enumerate(((13,16,18,20),(14,17,19,21))):
        ids = [guided_joints.index(j) for j in joints]
        result[:,:,ids] = smooth_correction(angles[:,:,ids]*active[:,:,h,None,None],valid)
    return result


def guide_endpoint(model, reference, data, iterations, support_guide=None, *, reuse_support=False):
    from mix.motion.contact_support import geometry
    """Bounded gradient guidance on a clean endpoint, within sampling."""
    reference = reference.detach()
    valid = data['frame_valid'].clone()
    if model.mix_actor is not None:
        valid[1-model.mix_actor] = 0
    stance = (model.last_gait_plan['state'].detach().argmax(-1) == 0).to(valid)*valid[..., None]
    if support_guide is not None:
        if not reuse_support:
            support_guide.initialize(model, reference, data)
        if hasattr(support_guide, 'prepare_endpoint'):
            support_guide.prepare_endpoint(reference)
        stance = torch.where(support_guide.constraint_mask,
            support_guide.stance.to(valid)*valid[..., None],stance)
    stability = support_guide is not None and hasattr(support_guide,'stability_loss')
    joints = tuple(support_guide.torso_joints)+GUIDED_JOINTS if stability else GUIDED_JOINTS
    active = data['contact_valid'].reshape(*valid.shape, 2)*valid[..., None]
    target = data['contact_points'].reshape(*valid.shape, 2, 3).detach()
    root_correction = None
    if support_guide is not None and getattr(model, 'root_continuity_v49_enabled', False):
        from mix.motion.root_continuity import RootCorrection
        if getattr(model, 'drift_guidance_v49', False):
            from mix.motion.drift import DriftRootCorrection as RootCorrection
        if getattr(model,'feasible_guidance_v49',False):
            from mix.motion.feasible import FeasibleRootCorrection as RootCorrection
        root_correction = RootCorrection(support_guide, valid)
    with torch.no_grad():
        original = geometry(model, reference, data)
        from mix.motion.objectives.body_self_collision import scoped_body_self_collision
        from mix.motion.objectives.posture_constraints import pair_depth
        original_self = scoped_body_self_collision(original['world'])
        original_pair = pair_depth(original['world']) if model.mix_actor is None else None
        original_arm = model.natural_arm_prior.score(raw_rotations(reference)).clamp_min(1)
        original_rotation = raw_rotations(reference)[:, :, :22]
        original_steps = original_rotation[:, :-1].transpose(-1,-2) @ original_rotation[:, 1:]
        original_acceleration = torch.diff(original_steps,dim=1).norm(dim=(-1,-2))/math.sqrt(2)
    with torch.enable_grad():
        angles = reference.new_zeros(*valid.shape, len(joints), 3).requires_grad_()
        translation = reference.new_zeros(*valid.shape, 3).requires_grad_()
        optimizer = torch.optim.Adam([angles, translation], lr=.012)
        limits = reference.new_tensor(([5]*len(support_guide.torso_joints) if stability else [])+[18,18,22,22,12,12,8,8,15,15,35,35,40,40,18,18])*math.pi/180
        for iteration in range(iterations):
            optimizer.zero_grad(set_to_none=True)
            applied_angles = guided_angles(angles,active,valid,joints)
            if stability:
                applied_angles = support_guide.smooth_torso_correction(applied_angles,valid,joints)
            applied_translation = root_correction.apply(translation) if root_correction else translation
            candidate = _apply_correction(reference, applied_angles, applied_translation,joints)
            state = geometry(model, candidate, data)
            if (getattr(model,'volume_collision_v53',False)
                    and support_guide is not None
                    and getattr(support_guide,'object_avoidance',True)
                    and getattr(support_guide,'final_flow_node_v53',False)
                    and iteration == iterations//2):
                # Re-evaluate horizontal escape after the first half has
                # restored floor support. This remains inside the same Flow
                # endpoint optimization and never changes the gait clock.
                from mix.motion.volume_collision import prepare_recovery
                prepare_recovery(support_guide,state,data)
                if root_correction is not None:
                    root_correction.remaining=torch.minimum(
                        support_guide.recovery_limit_v53[...,None],
                        (.38-support_guide.root_correction_spent_v49).clamp_min(0))
            distance = (state['palm']-target).norm(dim=-1)
            contact = 8*reduce_channels(robust(F.relu(distance-.05)/.03), active)
            ground = 35*reduce_channels(robust((state['sole']-.002)/.01), stance)
            penetration = 40*reduce_channels(robust(F.relu(-state['sole'])/.01), valid)
            swing = reduce_channels(robust((state['sole']-original['sole'].clamp_min(.002))/.03), valid[..., None]-stance)
            if support_guide is not None:
                swing = support_guide.loss(state, valid, original, stance)
            support_pair = stance[:, 1:]*stance[:, :-1]
            ankles = state['world'][:, :, [7,8]]
            stationary = model.mix_v2['guidance_stationary_weight']*reduce_channels(
                robust(torch.diff(ankles, dim=1).norm(dim=-1)/.01), support_pair)
            pose = .5*(angles/limits[None, None, :, None]).square().mean()
            temporal = angles.sum()*0
            if reference.shape[1] > 2:
                temporal = 2*(torch.diff(applied_angles, n=2, dim=1)/.025).square().mean()
                temporal += 2*(torch.diff(applied_translation, n=2, dim=1)/.01).square().mean()
                if root_correction:
                    pair = valid[:, 1:]*valid[:, :-1]
                    temporal += 2*reduce_channels(robust(torch.diff(applied_translation, dim=1)/.01), pair)
                rotation = raw_rotations(candidate)[:, :, :22]
                steps = rotation[:, :-1].transpose(-1,-2) @ rotation[:, 1:]
                acceleration = torch.diff(steps,dim=1).norm(dim=(-1,-2))/math.sqrt(2)
                triple = valid[:,2:]*valid[:,1:-1]*valid[:,:-2]
                temporal += model.mix_v2['guidance_angular_excess_weight']*reduce_channels(
                    robust(F.relu(acceleration-original_acceleration-.02)/.03),triple)
            # Horizontal root cannot chase contact; small vertical correction
            # is allowed jointly with leg rotations to remove floating.
            root = .1*(applied_translation[..., 1]/.10).square().mean() + 10*(applied_translation[..., [0,2]]/.01).square().mean()
            if support_guide is not None:
                root = .1*(applied_translation[..., 1]/.10).square().mean() + (applied_translation[..., [0,2]]/.06).square().mean()
            self_depth = scoped_body_self_collision(state['world'])
            collision = 30*reduce_channels(robust(F.relu(self_depth-original_self.clamp_min(.005))/.01),valid)
            if original_pair is not None:
                depth = pair_depth(state['world'])
                collision += 30*reduce_channels(robust(F.relu(depth-original_pair.clamp_min(.005))/.01).flatten(-2).repeat_interleave(2,0),valid)
            arm_score = model.natural_arm_prior.score(raw_rotations(candidate))
            natural = 8*reduce_channels(F.relu(arm_score-original_arm).square(),valid)
            from utils.foot_geometry import coordinates
            foot_radius = coordinates(raw_rotations(candidate),model.foot_pose_center,model.foot_pose_radius).norm(dim=-1)
            natural += 10*reduce_channels(F.relu(foot_radius-1).square(),valid)
            stabilization = support_guide.stability_loss(model,candidate,state,valid) if stability else candidate.sum()*0
            cost = contact+ground+penetration+swing+stationary+pose+temporal+root+collision+natural+stabilization
            gradients = torch.autograd.grad(cost, (angles, translation))
            for variable, gradient in zip((angles, translation), gradients):
                if not torch.isfinite(gradient).all():
                    raise RuntimeError('Nonfinite guidance gradient')
                variable.grad = gradient
            optimizer.step()
            with torch.no_grad():
                angles.mul_((limits[None,None,:,None]/angles.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp_max(1))
                angles.mul_(valid[...,None,None])
                if support_guide is None:
                    translation[..., [0,2]] = 0
                elif root_correction is None:
                    support_guide.bound_translation(reference,translation)
                translation[..., 1].clamp_(-.12,.12)
                translation.mul_(valid[...,None])
                # Corrections taper over two neighbouring free frames. Distant
                # inactive hands are unchanged; contact masks never change.
                for joint in (13,16,18,20):
                    angles[:,:,joints.index(joint)] *= active[:,:,0,None]
                for joint in (14,17,19,21):
                    angles[:,:,joints.index(joint)] *= active[:,:,1,None]
                if stability:
                    support_guide.bound_torso(reference,angles,joints)
        final_angles = guided_angles(angles.detach(),active,valid,joints)
        if stability:
            final_angles = support_guide.smooth_torso_correction(final_angles,valid,joints)
        final_translation = root_correction.apply(translation.detach()) if root_correction else translation.detach()
        if root_correction:
            root_correction.commit(final_translation)
        result = _apply_correction(reference, final_angles, final_translation,joints).detach()
    return result


@torch.no_grad()
def sample(model, data, steps=50, seed=42, guidance=True, support_guide=None, *, physics_refiner=None):
    context = nullcontext()
    if getattr(model, 'shared_plan_v50_enabled', False):
        from mix.motion.shared_plan import lifecycle
        context = lifecycle(model)
    with context:
        return _sample(model,data,steps,seed,guidance,support_guide,physics_refiner=physics_refiner)


@torch.no_grad()
def _sample(model, data, steps=50, seed=42, guidance=True, support_guide=None, *, physics_refiner=None):
    from mix.motion.checkpoint_io import inference
    from model.backbone import NewMotionModel
    if 'conditioning_contact_points' in data:
        geometry = {k: v for k, v in data.items() if k in ('object_mesh_path', '_round6_mesh') or k.startswith('collision_')}
        data = dict(inference(data), **geometry)
    was_training = model.training
    model.eval()
    guarded = guidance and getattr(model, 'drift_guidance_v49', False)
    if guarded:
        from mix.motion.drift import DriftGuide
        if not isinstance(support_guide, DriftGuide):
            raise ValueError('V49 drift guidance requires DriftGuide')
    if support_guide is not None:
        support_guide.reset()
    try:
        device = data['frame_valid'].device
        gen = torch.Generator(device=device).manual_seed(seed)
        b,t = data['frame_valid'].shape
        x = torch.randn(b,t,model.input_feats,device=device,generator=gen)
        schedule = {max(0,steps-8), max(0,steps-4), steps-1} if guidance else set()
        applied = []
        physics_trace = None
        for i in range(steps):
            tau = 1-i/steps
            velocity = model._predict_velocity(x,data,x.new_full((b,),tau))
            if getattr(model, 'shared_plan_v50_enabled', False) and i >= int(.75*steps):
                if model._shared_plan_v50 is None:
                    from mix.motion.shared_plan import detached
                    model._shared_plan_v50 = detached(model.last_gait_plan)
            if i in schedule:
                if support_guide is not None:
                    support_guide.final_flow_node_v53=(i==steps-1)
                original_next = x-velocity/steps if guarded else None
                endpoint = NewMotionModel._decode_motion(model,x-tau*velocity,frame_valid=data['frame_valid'])
                if getattr(model, 'canonical_neutral_shape', False):
                    endpoint = apply_identity(endpoint, data)
                iterations = model.mix_v2['guidance_final_iterations'] if i==steps-1 else model.mix_v2['guidance_iterations']
                if support_guide is None:
                    corrected = guide_endpoint(model,endpoint,data,iterations)
                else:
                    corrected = guide_endpoint(model,endpoint,data,iterations,support_guide=support_guide)
                normalized = (corrected-model.global_mean)/model.global_std
                velocity = (x-normalized)/tau
                receipt = dict(step=i+1,iterations=iterations)
                if guarded:
                    contact_guard = getattr(model, 'contact_root_guard_relaxed', False)
                    contact_valid = data.get('contact_valid')
                    has_contact = (contact_valid is not None and
                                   bool((contact_valid > .5).any().item()))
                    guard_limit = (getattr(model, 'contact_root_guard_limit_m', .06)
                                   if contact_guard and has_contact else .02)
                    from mix.motion.drift import bounded_feedback
                    if getattr(model,'feasible_guidance_v49',False):
                        from mix.motion.feasible import bounded_feedback as feasible_feedback
                        feasible_feedback = getattr(support_guide, 'check_feedback', feasible_feedback)
                        accepted,guard=feasible_feedback(model,original_next,x-velocity/steps,
                            data,i+1,steps,support_guide,limit=guard_limit)
                    else:
                        accepted, guard = bounded_feedback(model, original_next, x-velocity/steps,
                            data, i+1, steps, limit=guard_limit)
                    guard['contact_root_guard'] = bool(contact_guard and has_contact)
                    guard['contact_root_guard_limit_m'] = float(guard_limit)
                    velocity = (x-accepted)*steps
                    receipt['future_root_guard'] = guard
                applied.append(receipt)
            x = x-velocity/steps
            if physics_refiner is not None and i == steps-2:
                x, physics_trace = physics_refiner(x)
                physics_trace['step'] = i + 1
        result = NewMotionModel._decode_motion(model,x,frame_valid=data['frame_valid'])
        if getattr(model, 'canonical_neutral_shape', False):
            result = apply_identity(result, data)
        model.last_guidance_v2 = dict(enabled=guidance,applied=applied,postprocess=False,
            cma=physics_trace is not None,gt_pose_supplied=False,contact_mask_unchanged=True)
        if physics_trace is not None:
            model.last_guidance_v2['physics'] = physics_trace
        model.last_guidance_v2['shared_plan_v50'] = bool(getattr(model, 'shared_plan_v50_enabled', False))
        model.last_guidance_v2['shape_policy'] = (
            'canonical_neutral_smplx_beta_zero' if getattr(model, 'canonical_neutral_shape', False) else 'learned')
        model.last_guidance_v2['contact_root_guard_policy'] = dict(
            relaxed=bool(getattr(model, 'contact_root_guard_relaxed', False)),
            limit_m=float(getattr(model, 'contact_root_guard_limit_m', .06)),
            default_limit_m=.02)
        if support_guide is not None:
            model.last_guidance_v2['support_guidance'] = support_guide.metadata()
        return result
    finally:
        model.train(was_training)
