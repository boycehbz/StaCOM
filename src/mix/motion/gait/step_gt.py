from dataclasses import dataclass

import torch

import torch.nn.functional as F

from mix.motion.gait import learned_gait as g

from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS, leg_native

from mix.motion.gait.locomotion import world_points

from mix.motion.gait.root_step_stance import points, intervals

from mix.motion.gait.root_step_body_frame import canonical

@dataclass(frozen=True)
class Settings:
    prediction: float = 4.
    position: float = 2.
    velocity: float = .25
    height: float = 1.
    heel_difference: float = 1.
    toe_order: float = 2.
    stance: float = 1.
    progress: float = .5
    jitter: float = 2.
    lateral_separation: float = 1.
    heel_margin_m: float = .05
    ankle_pose: float = 0.
    ankle_velocity: float = 0.

def mean(value, mask):
    while value.ndim > mask.ndim:
        value = value.mean(-1)
    return (value*mask).sum()/mask.sum().clamp_min(1)

def teacher_states(heights, fps=30., exclusive=False):
    """Three states from recorded foot excursions, without clamped world zero.

    A per-marker recorded low reference removes the clip's vertical offset.
    It is a detached training label, never a generated support membership list.
    All-frame position/velocity losses remain active regardless of this label.
    """
    reference = torch.quantile(heights.detach(), .1, dim=0)
    scores = g.state_log_probabilities(heights, fps, baseline=reference)
    if exclusive:
        from mix.motion.gait.exclusive_gait import labels
        return labels(scores)
    return scores.argmax(-1).detach()

def heel_target(teacher_difference, margin=.05):
    """Continuous takeoff/landing ramps, 5 cm once GT separation reaches 3 cm.

    No max-over-window switch: every deficient central-swing frame still has
    a gradient even after another frame has reached the requested height.
    """
    magnitude = teacher_difference.abs()
    u = (magnitude/.03).clamp(0, 1)
    ramp = u.square()*(3-2*u)
    return teacher_difference + teacher_difference.sign()*F.relu(margin-magnitude)*ramp

def articulation(local, teacher, world, truth, valid, fps, margin):
    ids = [4, 5, 7, 8, 10, 11, 60, 61, 62, 63, 64, 65]
    # Knees, ankles and feet each get equal group weight. GT root orientation
    # has been removed on the teacher side; generated root cannot supply lift.
    position = sum(mean(g.robust(local[:, ix]-teacher[:, ix], .05), valid)
                   for ix in ([4, 5], [7, 8], [10, 11, 60, 61, 62, 63, 64, 65]))/3
    velocity = world.sum()*0
    if len(world) > 1:
        pair = valid[1:]*valid[:-1]
        velocity = mean(g.robust((torch.diff(local[:, ids], dim=0)
                                  -torch.diff(teacher[:, ids], dim=0))*fps, .5), pair)
    p, q = points(local), points(teacher.detach())
    weights = local.new_tensor((.25, .25, 2., 1.))
    height = mean((g.robust(p[..., 1]-q[..., 1], .035)*weights).sum(-1)/weights.sum(), valid[:, None].expand(-1, 2))
    # Signed difference teaches BOTH sides and actual rising and lowering.
    difference = p[:, 0, 2, 1]-p[:, 1, 2, 1]
    target = heel_target(q[:, 0, 2, 1]-q[:, 1, 2, 1], margin)
    separation = mean(g.robust(difference-target, .035), valid)
    # World-up foot pitch has a leg-only derivative. No root-height or tilt
    # derivative is allowed to satisfy this anatomical inequality.
    actual = points(world)
    toe_excess = F.relu(actual[:, :, :2, 1]-actual[:, :, 2:3, 1])
    toe_order = mean(g.robust(toe_excess, .025), valid[:, None].expand(-1, 2))
    return position, velocity, height, separation, toe_order

def support_terms(world, truth, root, labels, valid, fps):
    """All-frame world displacement: stance stands, swing follows GT motion.

    No categorical state selects any frame. Exact GT has zero loss at every
    speed. The same equation reaches legs and horizontal root, never root Y.
    """
    physical = world-world[:, :1]+root[:, None]
    p, q = points(physical), points(truth.detach())
    result = world.sum()*0;count=0
    for lag in (1, 3, 6):
        if len(world)<=lag:continue
        pair=valid[lag:]*valid[:-lag]
        actual=(p[lag:]-p[:-lag])[..., [0, 2]]
        desired=(q[lag:]-q[:-lag])[..., [0, 2]]
        result=result+mean(g.robust(actual-desired, .02*lag),pair[:, None].expand(-1, 2))
        count+=1
    return result/max(count,1)

def lateral_separation(local, valid):
    """Anatomical left/right ordering in the pelvis frame, not world axes."""
    lateral=F.normalize((local[:,2]-local[:,1]).detach(),dim=-1,eps=1e-6)
    hip_width=(local[:,2]-local[:,1]).detach().norm(dim=-1)
    costs=[]
    for left,right in ((7,8),(62,65)):
        signed=((local[:,right]-local[:,left])*lateral).sum(-1)
        costs.append(mean(g.robust(F.relu(.4*hip_width-signed),.05),valid))
    return sum(costs)/len(costs)

def progress_terms(root, local, gt_root, teacher, gt_rotation, valid):
    """Bidirectional root/leg progress residual, original GT clock.

    A moving pelvis with frozen legs incurs leg AND root gradients. A fixed
    GT component prevents stopping the root from erasing the leg request.
    The target is symmetric, so merely reducing root speed cannot satisfy it.
    """
    from mix.motion.gait.root_foot_pacing import root_progress_cost
    value = root_progress_cost(root, local, gt_root, teacher, gt_rotation)
    # Keep whole-clip travel; this term has no vertical/root-rotation route.
    if len(root) > 1:
        end = (root[-1]-root[0])-(gt_root[-1]-gt_root[0]).detach()
        value = value+.25*g.robust(end[[0, 2]], .1).mean()
    return value

def jitter_terms(local, teacher, rotation, gt_rotation, valid, fourth_scale=1.):
    """Penalize extra acceleration rather than natural swing speed."""
    from mix.motion.gait.root_foot_pacing import rotation_jitter
    from mix.motion.gait.learned_gait_forward import fourth_residual
    ids = [4, 5, 7, 8, 60, 61, 62, 63, 64, 65]
    result = rotation_jitter(rotation, gt_rotation)
    if len(local) >= 5:
        pair = valid[:-4]*valid[1:-3]*valid[2:-2]*valid[3:-1]*valid[4:]
        excess = fourth_residual(local[:, ids])-fourth_residual(teacher[:, ids].detach())
        result = result+fourth_scale*mean(g.robust(excess, .005), pair)
    return result

def losses(model, x, data, t, target_native):
    from mix.motion.gait.toe_heel_integrated import segments
    from mix.motion.gait.root_foot_pacing import horizontal_root
    s = Settings(**model.step_gt_settings)
    repair=None
    sole_heights=None
    if getattr(model,'foot_landing_repair_enabled',False):
        from mix.motion.refinement.foot_landing_repair import settings,leg_surface
        repair=settings(model)
    if repair and (repair.swing_clearance_weight or repair.sole_gt_tracking_weight or repair.training_true_stance_weight):
        native,sole_heights=leg_surface(model,x,data)
        world=world_points(native,data)
    else:
        world = world_points(leg_native(model, x), data)
    truth = world_points(target_native.detach(), data).detach()
    rotations = model.rotations(x)
    gt_rotations = model.rotations(model._encode_motion(data)).detach()
    axes = data.get('motion_frame', data['obj_pose'])[..., :3, :3].detach()
    roots = horizontal_root(model, x, data, world)
    r = axes@rotations[:, :, 0].detach()
    gr = axes@gt_rotations[:, :, 0]
    sums = {k: x.sum()*0 for k in g.NAMES}
    count = 0
    time = model.time_weight(t)
    for b, a, z in segments(data['frame_valid']):
        w, gt = world[b, a:z], truth[b, a:z]
        valid = data['frame_valid'][b, a:z].to(x)
        local = canonical(w, r[b, a:z])
        teacher = canonical(gt, gr[b, a:z]).detach()
        labels = teacher_states(points(gt)[..., 1], model.motion_fps,
                                exclusive=model.learned_gait_settings.exclusive_states)
        logits = model.last_gait_plan['logits'][b, a:z]
        frequency = torch.bincount(labels.flatten(), minlength=3).to(x)
        weight = (frequency.sum()/frequency.clamp_min(1)).sqrt().clamp(max=4.)
        teach = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), weight=weight/weight.mean())
        execution = x.sum()*0
        if getattr(model, 'gait_head_repair_enabled', False):
            from mix.motion.gait import gait_head_repair as head_repair
            head_settings = head_repair.Settings(**model.gait_head_repair_settings)
            teach = head_repair.prediction_terms(logits[None], labels[None], valid[None], head_settings)['total']
            execution = head_settings.execution*head_repair.execution_cost(
                points(w)[..., 1], points(gt)[..., 1],
                model.last_gait_plan.get('decoder_state',model.last_gait_plan['state'])[b, a:z], model.motion_fps,
                selection_gradient=head_settings.execution_selection_gradient,
                markerwise=head_settings.execution_markerwise,
                teacher_reference=head_settings.execution_teacher_reference)
        pos, vel, height, gap, pitch = articulation(local, teacher, w, gt, valid, model.motion_fps, s.heel_margin_m)
        if repair:
            from mix.motion.refinement.foot_landing_repair import settings,training_landing,chain_coordination,swing_clearance
            repair=settings(model)
            height=height+repair.training_landing_weight*training_landing(w,gt,valid)
            if sole_heights is not None:
                clearance,_=swing_clearance(sole_heights[b,a:z],labels,valid,repair.swing_clearance_m,
                                          continuous=repair.continuous_clearance,decay_lowering=repair.continuous_lowering)
                height=height+repair.swing_clearance_weight*clearance.sum()/valid.sum().clamp_min(1)
                if repair.sole_gt_tracking_weight:
                    from mix.motion.refinement.foot_landing_repair import sole_gt_tracking
                    if 'gt_sole_height' not in data:
                        raise ValueError('GT sole tracking requires verified cached gt_sole_height')
                    track,_=sole_gt_tracking(sole_heights[b,a:z],data['gt_sole_height'][b,a:z],
                                             labels,valid,repair.swing_clearance_m,continuous=repair.continuous_clearance,decay_lowering=repair.continuous_lowering)
                    height=height+repair.sole_gt_tracking_weight*track.sum()/valid.sum().clamp_min(1)
                if repair.training_true_stance_weight:
                    from mix.motion.gait.gait_continuity import stance_terms
                    floor=torch.as_tensor(data.get('ground_height',model.ground_height),device=x.device,dtype=x.dtype)
                    if floor.ndim==1:floor=floor[:,None]
                    floor=torch.broadcast_to(floor,data['frame_valid'].shape)[b,a:z]
                    markers=points(w)[:,:,:3].clone();markers[...,1]-=floor[:,None,None]
                    physical=stance_terms(markers,sole_heights[b,a:z],labels,valid,model.motion_fps)
                    height=height+repair.training_true_stance_weight*(
                        (physical['ground']+physical['flat']).sum()/valid.sum().clamp_min(1)+.1*physical['speed'])
            # Reallocate position budget instead of duplicating all-chain weight.
            if repair.chain_mix:
                pos=(1-repair.chain_mix)*pos+repair.chain_mix*chain_coordination(local,teacher,valid)
        stance = support_terms(w, gt, roots[b, a:z], labels, valid, model.motion_fps)
        progress = progress_terms(roots[b, a:z], local, gt[:, 0], teacher, gr[b, a:z], valid)
        # Teach the condition-only planner the same equation as the emitted
        # root. Only its horizontal position is live; height/heading retain
        # their original GT constraints and cannot manufacture heel clearance.
        plan_root = model.last_motion_plan['position'][b, a:z]
        horizontal = plan_root.new_tensor((1., 0., 1.))
        plan_root = plan_root.detach()+(plan_root-plan_root.detach())*horizontal
        stance = stance+.1*support_terms(w.detach(), gt, plan_root, labels, valid, model.motion_fps)
        progress = progress+.1*progress_terms(plan_root, local.detach(), gt[:, 0], teacher, gr[b, a:z], valid)
        jitter = jitter_terms(local, teacher, rotations[b, a:z, list(LEG_ROTATIONS)],
                              gt_rotations[b, a:z, list(LEG_ROTATIONS)], valid,
                              fourth_scale=repair.fourth_difference_scale if repair else 1.)
        ankle_cost = x.sum()*0
        if s.ankle_pose or s.ankle_velocity:
            from mix.motion.gait.ankle_execution import teaching
            ankle_pose, ankle_velocity = teaching(rotations[b, a:z], gt_rotations[b, a:z], valid)
            # Same route is called by ordinary and generated-rollout training.
            # Local joint rotations have no root/shape derivative.
            ankle_cost = s.ankle_pose * ankle_pose + s.ankle_velocity * ankle_velocity
        values = (s.prediction*teach, s.height*height+s.heel_difference*gap+execution,
                  s.position*pos+s.velocity*vel+s.toe_order*pitch+s.lateral_separation*lateral_separation(local,valid)+ankle_cost,
                  s.stance*stance, s.progress*progress, s.jitter*jitter)
        for key, value in zip(g.NAMES, values):
            sums[key] = sums[key]+value*(z-a)*(1 if key == 'gait_prediction' else time[b])
        count += z-a
    result={key+'_loss': value/max(count, 1) for key, value in sums.items()}
    if getattr(model,'trajectory_step_enabled',False):
        from mix.motion.gait.trajectory_step_plan import losses as event_losses
        if sole_heights is None:
            from mix.motion.refinement.foot_landing_repair import leg_surface
            _,sole_heights=leg_surface(model,x,data)
        physical=world-world[:,:,:1]+roots[:,:,None]
        result.update(event_losses(model,x,data,physical,truth,r,gr,sole_heights))
    return result

def sampling_loss(model, x, frame):
    # Mild second-difference guidance; no cost on a steady swing's speed.
    # Avoid the previous nonlinear angular guidance in the Euler sampler,
    # which increased shaking in the matched trial.
    if x.shape[1] < 3:
        return x.sum()*0
    ids = [6*j+i for j in LEG_ROTATIONS for i in range(6)]
    q = x[:, :, ids]
    from mix.motion.refinement.swing_height_post import enabled, smoothness
    if enabled(model):
        return smoothness(q,frame)
    residual = q[:, 2:]-2*q[:, 1:-1]+q[:, :-2]
    valid = frame[:, 2:]*frame[:, 1:-1]*frame[:, :-2]
    return (residual.square().sum(-1)*valid).sum()/valid.sum().clamp_min(1)*.25
