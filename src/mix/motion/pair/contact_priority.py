import torch

import torch.nn.functional as F

from utils.foot_geometry import raw_rotations

from utils.body import native_from_motion

from utils.distance import collision_values, self_collision

from mix.motion.pair.thin_object import build, depth

from utils.rotation_conversions import axis_angle_to_matrix, matrix_to_rotation_6d, matrix_to_axis_angle

VERSION = 'contact_priority_arm_nullspace_v19'

ARM_IDS = (16, 18, 20, 17, 19, 21)

def task_step(jacobian, gradient_step, error, active, damping=1e-5):
    """Damped primary position correction plus the projected secondary step."""
    transpose = jacobian.transpose(-1, -2)
    gram = jacobian @ transpose
    inverse = torch.linalg.solve(gram + torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype)*damping,
                                 torch.cat((error[..., None], jacobian @ gradient_step[..., None]), -1))
    primary = (transpose @ inverse[..., :1]).squeeze(-1)
    secondary = gradient_step - (transpose @ inverse[..., 1:]).squeeze(-1)
    return torch.where(active[..., None], primary+secondary, gradient_step)

def global_rotations(rotations, parents):
    result = [rotations[:, :, 0]]
    for j in range(1, 22):
        result.append(result[int(parents[j])] @ rotations[:, :, j])
    return torch.stack(result, 2)

def hand_jacobian(rotations, native, hand_points, parents):
    global_r = global_rotations(rotations, parents)
    parent_ids = [int(parents[j]) for j in ARM_IDS]
    axes = global_r[:, :, parent_ids].transpose(-1, -2).reshape(*native.shape[:2], 2, 3, 3, 3)
    offset = hand_points[:, :, :, None, :] - native[:, :, list(ARM_IDS)].reshape(*native.shape[:2], 2, 3, 3)
    columns = torch.cross(axes, offset[..., None, :].expand_as(axes), dim=-1)
    position=columns.flatten(-3, -2).transpose(-1, -2)
    orientation=axes.flatten(-3, -2).transpose(-1, -2)
    return torch.cat((position,orientation),-2)

def reference_plane(rest_direction, rotations):
    direction = F.normalize(rest_direction, dim=-1)
    bent = (rotations @ direction[..., None]).squeeze(-1)
    normal = torch.cross(direction, bent, dim=-1)
    norm = normal.norm(dim=-1)
    confidence = ((norm-.1)/.15).clamp(0, 1)
    return F.normalize(normal, dim=-1, eps=1e-8), confidence

def plane_error(rotations, rest_direction, normal, confidence):
    forearm = (rotations @ F.normalize(rest_direction, dim=-1)[..., None]).squeeze(-1)
    return (forearm*normal).sum(-1).square()*confidence

def apply_step(motion, step):
    rotations = raw_rotations(motion)
    replacement = axis_angle_to_matrix(step.reshape(*motion.shape[:2], 6, 3)) @ rotations[:, :, list(ARM_IDS)]
    six = motion[..., :312].reshape(*motion.shape[:2], 52, 6).clone()
    six[:, :, list(ARM_IDS)] = matrix_to_rotation_6d(replacement)
    return torch.cat((six.flatten(-2), motion[..., 312:]), -1)

def geometry_reference(model, motion, reference):
    decoder = model.smpl.joint_decoder
    betas = motion[..., 312:322].detach()
    joints = decoder.joint_template + torch.einsum('btk,jck->btjc', betas, decoder.joint_dirs[..., :10])
    rest = joints[:, :, [20, 21]]-joints[:, :, [18, 19]]
    r = raw_rotations(reference).detach()
    normal, confidence = reference_plane(rest, r[:, :, [18, 19]])
    return dict(rotations=r, rest=rest, normal=normal, confidence=confidence)

def arm_quality(rotations, ref, valid):
    plane = plane_error(rotations[:, :, [18, 19]], ref['rest'], ref['normal'], ref['confidence'])
    differences = (rotations[:, :, list(ARM_IDS)]-ref['rotations'][:, :, list(ARM_IDS)]).square().sum((-1, -2))/8
    differences = differences.reshape(*valid.shape, 2, 3)
    # Shoulder is allowed to coordinate while elbow/wrist stay near generated
    # motion. The actual forearm plane is used, not the total rotation AA axis.
    value = 30*plane + (differences*differences.new_tensor([.25, 1., 1.5])).sum(-1)
    denominator = valid.sum(1).clamp_min(1)[:, None]
    return (value*valid[..., None]).sum(1)/denominator

@torch.no_grad()
def refine(model, motion, data, reference, iterations=80):
    if reference.shape != motion.shape:
        raise ValueError('V19 requires the matching pre-contact generated reference')
    base = motion.detach().clone(); valid = data['frame_valid'].to(base)
    active = data['contact_valid'].reshape(*valid.shape, 2) > .5
    active = active & (valid[..., None] > .5)
    if base.shape[1]<3 or not active.any():
        model.last_v11_execution['contact_priority_v19']=dict(version=VERSION,accepted_candidates=0,
            fallback_to_contact_solution=True,reason='no_active_contact_or_too_few_frames',
            root_legs_fingers_unchanged=True,contact_labels_unchanged=True)
        return base
    target = data['contact_points'].reshape(*valid.shape, 2, 3)
    ref = geometry_reference(model, base, reference)
    from mix.motion.pair.arm_reference import gates
    gate = gates(active, valid, torch.zeros_like(active, dtype=base.dtype))
    thin = build(data, base)
    parents = model.smpl.model.parents[:22].tolist()
    hand_ids = [model.sparse_hands.ids[getattr(model.sparse_hands, 'palm_'+str(side))] for side in range(2)]
    sampled_ids = torch.unique(torch.cat((model.object_penetration_vertices, model.sparse_hands.ids)))
    bi = torch.arange(len(base), device=base.device)[:, None, None]
    ti = torch.arange(base.shape[1], device=base.device)[None, :, None]
    v0, n0 = native_from_motion(model, base)
    # One surface attachment per hand over the full sequence, never switch
    # vertex every frame to hide sliding. Contact labels/targets are untouched.
    attachment = []
    for side, ids in enumerate(hand_ids):
        selected = torch.zeros_like(valid, dtype=torch.long)+ids[0]
        for b in range(len(base)):
            mask=active[b,:,side]
            if mask.any():
                distance=(v0[b,mask][:,ids]-target[b,mask,side,None]).square().sum(-1).mean(0)
                selected[b]=ids[distance.argmin()]
        attachment.append(selected)
    attachment = torch.stack(attachment, -1)
    # Keep the solved surface attachment and palm orientation along the whole
    # smooth approach/release envelope, avoiding binary contact-boundary jumps.
    desired=v0[bi,ti,attachment].clone()
    desired_orientation=global_rotations(raw_rotations(base),parents)[:,:,[20,21]].clone()

    def measure(x, vertices, native):
        rotations = raw_rotations(x)
        nearest = torch.stack([(vertices[:, :, ids]-target[:, :, side, None]).norm(dim=-1).amin(-1)
                               for side, ids in enumerate(hand_ids)], -1)
        attached = (vertices[bi, ti, attachment]-target).norm(dim=-1)
        collision = collision_values(vertices[:, :, sampled_ids], data, tolerance=.001)[0].amax(-1)
        thin_collision = depth(vertices[:, :, model.sparse_hands.ids], data, thin, clearance=0.).amax(-1)
        self_depth = self_collision(native).amax(-1)
        from mix.motion.objectives.posture_constraints import pair_depth
        from mix.motion.gait.locomotion import world_points
        pair = pair_depth(world_points(native, data)).amax((-1, -2)).repeat_interleave(2, 0)
        positions = (native[:, :, list(ARM_IDS)]-native[:, :, :1]).reshape(*valid.shape, 2, 3, 3)
        acc = torch.diff(positions, n=2, dim=1).norm(dim=-1)*900
        triple = valid[:, 2:]*valid[:, 1:-1]*valid[:, :-2]
        acc = acc*triple[..., None, None]
        increments = matrix_to_axis_angle(rotations[:, :-1, list(ARM_IDS)].transpose(-1, -2) @ rotations[:, 1:, list(ARM_IDS)]).norm(dim=-1)
        increments = increments.reshape(len(base), -1, 2, 3)*(valid[:, 1:]*valid[:, :-1])[..., None, None]
        return dict(nearest=nearest, attached=attached, collision=collision, thin=thin_collision,
            self_depth=self_depth, pair=pair, acceleration_max=acc.amax(1),
            acceleration_mean=acc.sum(1)/triple.sum(1).clamp_min(1)[:, None, None],
            angular_step= increments.amax(1), quality=arm_quality(rotations, ref, valid))

    before = measure(base, v0, n0)
    current = base.clone(); best = base.clone(); best_metrics = before
    best_quality = float(before['quality'].sum()); accepted = 0; trace = []
    step_scale=1.
    rejection = dict(contact=0, collision=0, dynamics=0, posture=0)
    for iteration in range(iterations):
        with torch.enable_grad():
            tangent = torch.zeros(*valid.shape, 2, 9, device=base.device, requires_grad=True)
            candidate = apply_step(current, tangent)
            vertices, native = native_from_motion(model, candidate)
            rotations = raw_rotations(candidate)
            quality = arm_quality(rotations, ref, valid).mean()
            relative = (native[:, :, list(ARM_IDS)]-native[:, :, :1]).reshape(*valid.shape, 2, 3, 3)
            acceleration = torch.diff(relative, n=2, dim=1)*900
            triple = valid[:, 2:]*valid[:, 1:-1]*valid[:, :-2]
            smooth = (acceleration.square().sum(-1)*triple[..., None, None]).sum()/triple.sum().clamp_min(1)/6
            object_depth=collision_values(vertices[:,:,sampled_ids],data,tolerance=.001)[0].amax(-1)
            self_depth=self_collision(native).amax(-1)
            object_excess=F.relu(object_depth-before['collision']-.0005)
            self_excess=F.relu(self_depth-before['self_depth']-.0005)
            loss = quality+.0005*smooth+4000*(object_excess.square()+self_excess.square()).mean()
            gradient = torch.autograd.grad(loss, tangent)[0]
        # Smooth the proposed motion along time before task projection. The
        # projection restores the primary contact constraint after smoothing.
        g = gradient.permute(0, 2, 3, 1).reshape(-1, 1, base.shape[1])
        g = F.avg_pool1d(F.pad(g, (7, 7), mode='replicate'), 15, stride=1)
        gradient = g.reshape(len(base), 2, 9, base.shape[1]).permute(0, 3, 1, 2)
        scale = gradient.norm(dim=-1).amax(1, keepdim=True).clamp_min(1e-8)
        gradient_step = -gradient/scale[..., None]*(.008 if iteration < iterations*2//3 else .003)*step_scale*gate[..., None]
        vertices, native = native_from_motion(model, current)
        points = vertices[bi, ti, attachment]
        jac = hand_jacobian(raw_rotations(current), native, points, parents)
        error = desired-points
        error = error*(.002/error.norm(dim=-1, keepdim=True).clamp_min(.002))
        current_orientation=global_rotations(raw_rotations(current),parents)[:,:,[20,21]]
        orientation_error=matrix_to_axis_angle(desired_orientation@current_orientation.transpose(-1,-2))
        error=torch.cat((error,orientation_error),-1)
        step = task_step(jac, gradient_step, error, gate>0)
        step = step*(.018/step.norm(dim=-1, keepdim=True).clamp_min(.018))
        step *= valid[..., None, None]
        current = apply_step(current, step).detach()
        if iteration>=8 and iteration % 4 != 3 and iteration != iterations-1:
            continue
        vertices, native = native_from_motion(model, current)
        stats = measure(current, vertices, native)
        # Allow at most 1 mm numerical drift per active hand/frame, never a
        # centimetre-scale tradeoff against naturalness or a double average.
        contact_ok = all(bool(((stats[k]-before[k])*active <= .001).all()) for k in ('nearest', 'attached'))
        collision_ok = all(bool(((stats[k]-before[k])*valid <= .001).all()) for k in ('collision', 'thin', 'self_depth', 'pair'))
        dynamics_ok = all(bool((stats[k] <= before[k]*1.02+1e-5).all()) for k in ('acceleration_max', 'acceleration_mean', 'angular_step'))
        posture_ok = bool((stats['quality'] <= before['quality']+1e-5).all())
        for key, ok in zip(rejection, (contact_ok, collision_ok, dynamics_ok, posture_ok)):
            rejection[key] += int(not ok)
        value = float(stats['quality'].sum())
        if contact_ok and collision_ok and dynamics_ok and posture_ok and value < best_quality-1e-6:
            best = current.clone(); best_metrics = stats; best_quality = value; accepted += 1
        elif not(contact_ok and collision_ok and dynamics_ok and posture_ok):
            current=best.clone()
            step_scale*=.5
        trace.append(dict(iteration=iteration, quality=value, contact_ok=contact_ok,
                          collision_ok=collision_ok, dynamics_ok=dynamics_ok, posture_ok=posture_ok,
                          contact_drift_max_m=float(((stats['nearest']-before['nearest'])*active).max()),
                          collision_increase_m={k:float(((stats[k]-before[k])*valid).max()) for k in ('collision','thin','self_depth','pair')},
                          dynamics_ratio={k:float((stats[k]/before[k].clamp_min(1e-4)).max()) for k in ('acceleration_max','acceleration_mean','angular_step')}))
        if step_scale<1/128:
            break
    locked = [j for j in range(52) if j not in ARM_IDS]
    assert torch.equal(best[..., 312:], base[..., 312:])
    assert torch.equal(best[..., :312].reshape(*valid.shape, 52, 6)[:, :, locked],
                       base[..., :312].reshape(*valid.shape, 52, 6)[:, :, locked])
    report = dict(version=VERSION, iterations=iterations, accepted_candidates=accepted,
        fallback_to_contact_solution=accepted == 0, rejection_counts=rejection,
        root_legs_fingers_unchanged=True, contact_labels_unchanged=True,
        contact_nonregression_tolerance_m=.001, anatomical_quality_approved=False,
        before_quality_by_actor_hand=before['quality'].tolist(),
        after_quality_by_actor_hand=best_metrics['quality'].tolist(),
        final_contact_drift_max_m=float(((best_metrics['nearest']-before['nearest'])*active).max()),
        final_collision_increase_m={k:float(((best_metrics[k]-before[k])*valid).max()) for k in ('collision','thin','self_depth','pair')},
        final_dynamics_ratio={k:float((best_metrics[k]/before[k].clamp_min(1e-4)).max()) for k in ('acceleration_max','acceleration_mean','angular_step')},trace=trace)
    model.last_v11_execution['contact_priority_v19'] = report
    return best
