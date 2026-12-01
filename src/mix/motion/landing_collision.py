"""Check final support-foot guidance against the moving object before accepting it."""
import numpy as np
import torch
from torch.nn import functional as F

from mix.motion.contact_support import geometry
from mix.motion.drift import complete_flow
from mix.motion.feasible import bounded_feedback
from mix.motion.gait.mesh_collision_audit import load_mesh
from mix.motion.gait.plan_gt_teacher import adapt_rotations, local_points
from mix.motion.gait.trajectory_step_plan import yaw_axes
from mix.motion.support_guidance import segments
from utils.distance import query_distance
from utils.foot_geometry import raw_rotations
from utils.hand_geometry import motion_frame, transform_points
from utils.rotation_conversions import matrix_to_axis_angle, matrix_to_rotation_6d


CONTACT_DEPTH = .003
DEPTH_TOLERANCE = .001


def mesh_depths(points, sides, mesh):
    import igl
    vertices = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.int64)
    lo, hi = mesh.bounds
    times, ids = np.where(((points >= lo) & (points <= hi)).all(axis=-1))
    depth = np.zeros((len(points), 2))
    if len(ids):
        q = np.ascontiguousarray(points[times, ids], dtype=np.float64)
        inside = np.abs(igl.fast_winding_number(vertices, faces, q)) > .85
        if inside.any():
            dist2, _, _ = igl.point_mesh_squared_distance(q[inside], vertices, faces)
            np.maximum.at(depth, (times[inside], sides[ids[inside]]), np.sqrt(dist2.clip(min=0)))
    return depth


@torch.no_grad()
def leg_depths(model, motion, data):
    """Maximum skin penetration per actor, frame and anatomical leg, in metres."""
    dominant = model.smpl.model.lbs_weights.argmax(-1)
    legs = ((1, 4, 7, 10), (2, 5, 8, 11))
    ids = [torch.where(torch.isin(dominant, dominant.new_tensor(joints)))[0] for joints in legs]
    sides = np.repeat([0, 1], [len(i) for i in ids])
    skin_ids = torch.cat(ids)
    frame = motion_frame(data)
    pose = data['obj_pose']
    valid = data['frame_valid'].bool()
    depths = np.zeros((*valid.shape, 2))
    paths = data.get('object_mesh_path')
    for actor in range(len(motion)):
        if model.mix_actor is not None and actor != model.mix_actor:
            continue
        mesh = data.get('_round6_mesh')
        if mesh is None and paths is not None:
            mesh = load_mesh(paths[actor])
        for times in valid[actor].nonzero().flatten().split(24):
            if not len(times):
                continue
            x = motion[actor:actor + 1, times]
            angles = matrix_to_axis_angle(raw_rotations(x)).reshape(len(times), -1)
            skin = model.smpl.output(x[0, :, 312:322], angles, x[0, :, 322:325]).vertices[:, skin_ids]
            src = frame[actor:actor + 1, times]
            target = pose[actor:actor + 1, times]
            if mesh is not None:
                local = transform_points(skin[None], src, target)[0].cpu().numpy()
                depth = mesh_depths(local, sides, mesh)
            else:
                grid = {k: data[k][actor:actor + 1] for k in
                        ('collision_grid', 'collision_hi', 'collision_lo', 'collision_scale')}
                signed, reliable = query_distance(skin[None], dict(grid, motion_frame=src, obj_pose=target))
                penetration = (-signed[0]).clamp_min(0) * reliable[0]
                depth = torch.stack([v.amax(-1) for v in penetration.split([len(i) for i in ids], -1)], -1).cpu().numpy()
            depths[actor, times.cpu().numpy()] = depth
    return depths


def worsening(before, after):
    """Compare disjoint collision intervals separately so one cannot mask another."""
    result = np.zeros_like(before)
    for actor in range(len(before)):
        for foot in (0, 1):
            base, trial = before[actor, :, foot], after[actor, :, foot]
            for start, end in segments(np.maximum(base, trial) > CONTACT_DEPTH):
                a, b = base[start:end], trial[start:end]
                if (b.max() > max(CONTACT_DEPTH, a.max()) + DEPTH_TOLERANCE
                        or (b > CONTACT_DEPTH).sum() > (a > CONTACT_DEPTH).sum()):
                    result[actor, start:end, foot] = np.where(b > CONTACT_DEPTH, (b - a).clip(min=0), 0)
    return result


def support_intervals(guide, increase):
    # Overlapping left/right supports share a pelvis. Try releasing the more
    # affected leg first; the acceptance check still measures both legs.
    constrained = (guide.stance & guide.constraint_mask).cpu().numpy()
    chosen = []
    for actor in range(len(increase)):
        candidates = []
        for foot in (0, 1):
            for start, end in segments(constrained[actor, :, foot]):
                severity = increase[actor, start:end, foot].max()
                if severity > 0:
                    candidates.append((severity, foot, start, end))
        intervals = []
        for _, foot, start, end in sorted(candidates, reverse=True):
            if all(end <= lo or hi <= start for lo, hi in intervals):
                chosen.append(dict(actor=actor, foot=foot, start=start, end=end))
                intervals.append((start, end))
    return chosen


def tapered_mask(mask, like):
    mask = torch.as_tensor(mask, device=like.device, dtype=like.dtype).transpose(1, 2)
    weight = mask.clone()
    for radius in range(1, 7):
        strength = .5 + .5 * np.cos(np.pi * radius / 7)
        weight = torch.maximum(weight, F.max_pool1d(mask, 2*radius+1, stride=1, padding=radius)*strength)
    return weight.transpose(1, 2)


def attenuate_leg_update(proposal, reference, increase, *, include_pelvis):
    """Reduce the affected leg update only around the offending frames."""
    weight = tapered_mask(increase > 0, proposal)
    result = proposal.clone()
    for foot, joints in enumerate(((1, 4, 7, 10), (2, 5, 8, 11))):
        for joint in joints:
            sl = slice(6*joint, 6*joint+6)
            result[..., sl] = torch.lerp(proposal[..., sl], reference[..., sl], weight[..., foot:foot+1])
    if include_pelvis:
        for sl in (slice(0, 6), slice(322, 325)):
            result[..., sl] = torch.lerp(proposal[..., sl], reference[..., sl], weight.amax(-1, keepdim=True))
    return result


def support_measurements(model, motion, data, spans):
    """Per planted foot, including when the sole floats or falls below the floor."""
    state = geometry(model, motion, data)
    ankle = state['world'][:, :, [7, 8]][..., [0, 2]].cpu().numpy()
    sole = state['sole'].cpu().numpy()
    rows = []
    for actor, foot, start, end in spans:
        path = ankle[actor, start:end, foot]
        drift = np.linalg.norm(path - path[:1], axis=-1)
        travel = np.linalg.norm(np.diff(path, axis=0), axis=-1).sum()
        height = np.abs(sole[actor, start:end, foot])
        rows.append((drift, travel, height))
    return rows


def preserves_support(before, after):
    # Compare each frame to this foot's motion from touchdown. A new safe
    # anchor can translate the entire stance without counting as a slide.
    for (drift, travel, height), (candidate, path_length, level) in zip(before, after):
        if (not np.isfinite(candidate).all() or not np.isfinite(path_length) or not np.isfinite(level).all()
                or np.any(candidate > np.maximum(drift, .02) + .01)
                or path_length > travel + .04
                or np.any(level > np.maximum(height, .005) + .005)):
            return False
    return True


def fixed_foothold(motion, world, displacement, frame, valid, stance, runs, scale):
    """Translate a planted ankle path as one piece, keeping its height and foot orientation."""
    offsets = torch.zeros_like(displacement)
    for actor, foot, start, end, sample in runs:
        delta = displacement[actor, start:end, foot]
        shift = (delta.median(0).values if sample is None else delta[sample]).clone()
        shift[1] = 0
        offsets[actor, start:end, foot] = shift * scale * (.28 / shift.norm().clamp_min(1e-8)).clamp_max(1)
    for actor in range(len(motion)):
        for foot in (0, 1):
            for start, end in segments(valid[actor] & ~stance[actor, :, foot]):
                left = offsets[actor, start - 1, foot] if start else offsets.new_zeros(3)
                right = offsets[actor, end, foot] if end < motion.shape[1] else offsets.new_zeros(3)
                u = torch.linspace(0, 1, end-start+2, device=motion.device, dtype=motion.dtype)[1:-1, None]
                u = u**3 * (10 + u * (6*u - 15))
                offsets[actor, start:end, foot] = torch.lerp(left, right, u)
    rotations = raw_rotations(motion).clone()
    rotations[:, :, 0] = frame[..., :3, :3] @ rotations[:, :, 0]
    points = local_points(world, rotations[:, :, 0])
    local_offset = torch.einsum('btji,btfj->btfi', yaw_axes(rotations[:, :, 0]), offsets)
    solved, _ = adapt_rotations(rotations, points, points[:, :, [7, 8]] + local_offset, preserve_height=True)
    result = motion.clone()
    for foot in (0, 1):
        active = offsets[:, :, foot].any(-1, keepdim=True)
        for joint in (1+foot, 4+foot, 7+foot):
            sl = slice(6*joint, 6*joint+6)
            result[..., sl] = torch.where(active, matrix_to_rotation_6d(solved[:, :, joint]), motion[..., sl])
    return result


def landing_window(intervals, valid, frame_valid, like):
    region = np.zeros_like(valid)
    for iv in intervals:
        a, h, start, end = (iv[k] for k in ('actor', 'foot', 'start', 'end'))
        region[a, start:end, h] = True
        for lo, hi in segments(~valid[a, :, h] & frame_valid[a]):
            if hi == start or lo == end:
                region[a, lo:hi, h] = True
    return tapered_mask(region, like).amax(-1, keepdim=True)


def retry_support(model, reference, data, guide, intervals):
    from mix.motion.guidance import guide_endpoint
    guide.released_support = torch.zeros_like(guide.stance)
    try:
        for event in intervals:
            actor, foot, start, end = (event[k] for k in ('actor', 'foot', 'start', 'end'))
            guide.released_support[actor, start:end, foot] = True
        guide.root_correction_spent_v49 = guide._spent_before_endpoint_v49.clone()
        guide.root_correction_calls_v49 -= 1
        return guide_endpoint(model, reference, data, model.mix_v2['guidance_final_iterations'],
                              guide, reuse_support=True)
    finally:
        guide.released_support = None


@torch.no_grad()
def final_feedback(model, original_next, guided_next, data, steps, guide, limit):
    args = (data, steps, steps, guide, limit)
    accepted, guard = bounded_feedback(model, original_next, guided_next, *args)
    mesh = data.get('object_mesh_path') is not None or data.get('_round6_mesh') is not None
    grid = all(k in data for k in ('collision_grid', 'collision_hi', 'collision_lo', 'collision_scale'))
    record = dict(geometry='mesh' if mesh else 'grid' if grid else 'unavailable', released_supports=[])
    guard['landing_collision'] = record
    if not (mesh or grid) or not guard['accepted']:
        return accepted, guard
    reference = complete_flow(model, original_next, data, steps, steps)
    baseline = leg_depths(model, reference, data)
    accepted_motion = complete_flow(model, accepted, data, steps, steps)
    initial = leg_depths(model, accepted_motion, data)
    increase = worsening(baseline, initial)
    record.update(reference_hit_frames=(baseline > CONTACT_DEPTH).sum(1).tolist(),
                  original_hit_frames=(initial > CONTACT_DEPTH).sum(1).tolist())
    if not increase.any():
        record['accepted_hit_frames'] = record['original_hit_frames']
        return accepted, guard

    # The normal contact/ground/gait solve is the support reference. The
    # pre-guidance Flow output can already slide and sink in these frames.
    valid = (guide.stance & data['frame_valid'].bool()[..., None]).cpu().numpy()
    spans = [(a, h, s, e) for a in range(len(valid)) for h in (0, 1)
             if model.mix_actor is None or a == model.mix_actor
             for s, e in segments(valid[a, :, h])]
    planted = support_measurements(model, accepted_motion, data, spans)
    intervals = support_intervals(guide, increase)
    record.update(released_supports=intervals, support_intervals_checked=len(spans))
    # Keep the ordinary, grounded candidate if a local tradeoff is
    # infeasible. Never replace an entire stance with the raw Flow endpoint.
    best_motion, best_guard, best_depth = accepted, guard, initial
    best_spent = guide.root_correction_spent_v49.clone()
    best_label = 'grounded'
    attempts = []
    record['attempts'] = attempts

    def consider(normalized, label):
        nonlocal best_motion, best_guard, best_depth, best_spent, best_label
        candidate, receipt = bounded_feedback(model, original_next, normalized, *args)
        if not receipt['accepted']:
            attempts.append(dict(candidate=label, result='feedback_rejected'))
            return False
        final = complete_flow(model, candidate, data, steps, steps)
        if not preserves_support(planted, support_measurements(model, final, data, spans)):
            attempts.append(dict(candidate=label, result='support_rejected'))
            return False
        depth = leg_depths(model, final, data)
        clear = not worsening(baseline, depth).any()
        # If clearance and planting compete, prefer a Pareto improvement
        # in collision duration and peak for every leg over the grounded solve.
        frames = (depth > CONTACT_DEPTH).sum(1)
        previous = (best_depth > CONTACT_DEPTH).sum(1)
        peaks, previous_peaks = depth.max(1), best_depth.max(1)
        better = (np.all(frames <= previous) and np.all(peaks <= previous_peaks + DEPTH_TOLERANCE)
                  and (np.any(frames < previous) or np.any(peaks < previous_peaks - DEPTH_TOLERANCE)))
        if clear or better:
            best_motion, best_guard, best_depth = candidate, receipt, depth
            best_spent = guide.root_correction_spent_v49.clone()
            best_label = label
        attempts.append(dict(candidate=label, result='clear' if clear else 'partial' if better else 'collision_rejected'))
        return clear

    clear = False
    if intervals:
        retry = retry_support(model, reference, data, guide, intervals)
        # The re-solve is global. Only splice its affected actors/supports
        # with adjacent swing transitions; unrelated poses keep the first solve.
        frame_valid = data['frame_valid'].bool().cpu().numpy()
        weight = landing_window(intervals, valid, frame_valid, accepted)
        normalized = (retry - model.global_mean) / model.global_std
        clear = consider(torch.lerp(accepted, normalized, weight), 'release')

    if not clear:
        frame_valid = data['frame_valid'].bool().cpu().numpy()
        runs = []
        for actor, foot, start, end in spans:
            collision = increase[actor, start:end, foot]
            if not collision.any():
                continue
            # A later conflict cannot move an already planted opening pose.
            if (start == 0 or not frame_valid[actor, start-1]) and not collision[:6].any():
                continue
            deepest = int(initial[actor, start:end, foot].argmax())
            runs.append((actor, foot, start, end, deepest))
        if runs:
            world = geometry(model, accepted_motion, data)['world']
            displacement = geometry(model, reference, data)['world'][:, :, [7, 8]] - world[:, :, [7, 8]]
            median_runs = [(a, h, s, e, None) for a, h, s, e, _ in runs]
            for locations, label in ((runs, 'peak'), (median_runs, 'median')):
                for scale in (1., .65):
                    candidate = fixed_foothold(accepted_motion, world, displacement, motion_frame(data),
                                               frame_valid, valid, locations, scale)
                    normalized = (candidate - model.global_mean) / model.global_std
                    clear = consider(normalized, f'foothold_{label}_{scale:g}')
                    if clear:
                        break
                if clear:
                    break

    if not clear:
        # Try only local reductions, ending at the six-frame taper. Start
        # from the best support-safe proposal rather than a rejected retry.
        increase = worsening(baseline, best_depth)
        normalized_reference = (reference - model.global_mean) / model.global_std
        for with_pelvis in (False, True):
            local = attenuate_leg_update(best_motion, normalized_reference, increase, include_pelvis=with_pelvis)
            for fraction in (1., .5, .25):
                label = 'local_pelvis' if with_pelvis else 'local_leg'
                if consider(torch.lerp(best_motion, local, fraction), f'{label}_{fraction:g}'):
                    clear = True
                    break
            if clear:
                break
    record.update(selected=best_label, clearance_recovered=clear,
                  accepted_hit_frames=(best_depth > CONTACT_DEPTH).sum(1).tolist())
    guide.root_correction_spent_v49 = best_spent
    best_guard['landing_collision'] = record
    return best_motion, best_guard
