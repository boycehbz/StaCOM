"""One ground reference, complementary foot modes, articulated forward swing.

Enabled only by toe_heel_objective_version=integrated_v2. Historical objectives
remain available for checkpoint reproducibility. Root and shape are observations.
"""
import numpy as np
import torch
import torch.nn.functional as F

VERSION = 'integrated_v2'
NAMES = ('toe_heel_height', 'toe_heel_pitch', 'leg_forward_swing')
FOOT = (60, 61, 62, 63, 64, 65)


def reference_points(body, world, floor, target=False):
    """X/Z in horizontal body axes; Y relative to the SAME supplied world floor.

    No per-prediction floor estimate or pelvis-height subtraction for Y.
    Recorded below-ground foot landmarks are clamped to the plane individually;
    this does not shift a trajectory or reduce a foot to its lowest point.
    """
    height = world[..., 1]-floor[..., None]
    if target:
        height = height.clone()
        height[..., list(FOOT)] = height[..., list(FOOT)].clamp_min(0.)
    return torch.stack((body[..., 0], height, body[..., 2]), -1)


def foot_modes(points):
    """Invertible decomposition of all six individual toe/heel target heights.

    Common lift has [1,1,1] direction; pitch and toe roll have zero-sum
    directions. Height and attitude therefore cannot fight via a duplicated
    common vertical translation. No landmark error is invisible to all modes.
    """
    h = points[:, FOOT, 1].reshape(-1, 2, 3)
    common = h.mean(-1)
    pitch = (h[..., 0]+h[..., 1])/2-h[..., 2]
    roll = h[..., 0]-h[..., 1]
    return common, torch.stack((pitch, roll), -1)


def windows(length):
    for size in (24, 48):
        size = min(size, length)
        starts = list(range(0, length-size+1, max(1, size//2)))
        if starts[-1] != length-size:
            starts.append(length-size)
        for start in starts:
            yield slice(start, start+size)


def swing_stages(points):
    """No Y coordinate: thigh advance, shank relative to knee, foot to ankle.

    Each stage has equal weight; six foot landmarks do not drown out knees.
    The transformation retains whole-chain horizontal positions without adding
    a second copy of the old global chain position loss.
    """
    horizontal = points[..., [0, 2]]
    knees = horizontal[:, [4, 5]]
    ankles = horizontal[:, [7, 8]]
    feet = horizontal[:, [10, 60, 61, 62, 11, 63, 64, 65]].reshape(-1, 2, 4, 2)
    return knees, ankles-knees, feet-ankles[:, :, None]


def sequence_terms(pred, aligned_gt, fps=30., *, no_lift_windows=False):
    from mix.motion.gait.joint_gait import difference, smooth
    target = aligned_gt.detach()
    common, attitude = foot_modes(pred)
    gc, ga = foot_modes(target)
    emphasis = 1+2*(difference(smooth(gc), fps).abs()/.25).clamp(max=1.)
    height = (((common-gc)/.03).square()*emphasis).sum()/emphasis.sum().clamp_min(1.)
    height += .25*((difference(smooth(common), fps)-difference(smooth(gc), fps))/.3).square().mean()
    if not no_lift_windows:
        peaks = []
        for sl in windows(len(pred)):
            a, b = smooth(common[sl]), smooth(gc[sl])
            peaks.append(.5*(((a.amax(0)-b.amax(0))/.03).square().mean()
                             +((a.amin(0)-b.amin(0))/.03).square().mean()))
        height += .5*torch.stack(peaks).mean()

    # Complementary zero-sum foot attitude. GT toe-up remains legal.
    scale = attitude.new_tensor((.025, .025))
    pitch = ((attitude-ga)/scale).square().mean()
    pitch += .25*((difference(smooth(attitude), fps)-difference(smooth(ga), fps))/.25).square().mean()

    stages = []
    for p, g in zip(swing_stages(pred), swing_stages(target)):
        front, gf = p[..., 1], g[..., 1]
        value = ((front-gf)/.08).square().mean()
        value += .25*((difference(smooth(front), fps)-difference(smooth(gf), fps))/.6).square().mean()
        spans = []
        for sl in windows(len(pred)):
            for quantile in (.1, .9):
                spans.append(((torch.quantile(front[sl], quantile, dim=0)
                               -torch.quantile(gf[sl], quantile, dim=0))/.08).square().mean())
        value += .5*torch.stack(spans).mean()
        value += .25*(F.relu((p[..., 0]-g[..., 0]).abs()-.03)/.05).square().mean()
        if len(pred) >= 3:
            # Horizontal only, SAME filter for prediction and GT. Exact GT is
            # a stationary zero-loss point, including rapid legitimate steps.
            a = torch.diff(smooth(p), n=2, dim=0)*fps**2
            b = torch.diff(smooth(g), n=2, dim=0)*fps**2
            value += .05*F.smooth_l1_loss(a/5., b/5., beta=1.)
        stages.append(value)
    return dict(zip(NAMES, (height, pitch, torch.stack(stages).mean())))


def active_names(travel_enabled, no_lift_windows=False):
    from mix.motion.gait.travel_gait import LOSS_NAMES
    travel_names = tuple(n for n in LOSS_NAMES if not no_lift_windows or n != 'gait_step_launch')
    return ('gait_chain_rotation',)+NAMES+(travel_names if travel_enabled else ())


def geometry(model, native, target_native, data):
    from mix.motion.gait.walk_revised import body_points
    from mix.motion.gait.locomotion import world_points
    target_native = target_native.detach()
    w, gw = world_points(native, data), world_points(target_native, data).detach()
    floor = torch.as_tensor(data.get('ground_height', model.ground_height), device=w.device, dtype=w.dtype).detach()
    if floor.ndim == 1:
        floor = floor[:, None]
    floor = torch.broadcast_to(floor, w.shape[:2])
    p = reference_points(body_points(native, data), w, floor)
    g = reference_points(body_points(target_native, data), gw, floor, target=True).detach()
    return p, g, w, floor


def segments(frame_valid):
    for b in range(len(frame_valid)):
        edge = torch.diff(F.pad((frame_valid[b] > .5).to(torch.int8), (1, 1))).cpu().numpy()
        for start, end in zip(np.where(edge == 1)[0], np.where(edge == -1)[0]):
            yield b, start, end


def losses(model, x, data, t, target_native):
    from mix.motion.gait import joint_gait as gait
    from mix.motion.gait import travel_gait
    from mix.motion.gait.pelvis_relative_legs import leg_native, LEG_ROTATIONS
    from utils.rotation_conversions import matrix_to_rotation_6d
    p, g, w, floor = geometry(model, leg_native(model, x), target_native, data)
    r = matrix_to_rotation_6d(model.rotations(x)[:, :, LEG_ROTATIONS])
    gr = matrix_to_rotation_6d(model.rotations(model._encode_motion(data).detach())[:, :, LEG_ROTATIONS]).detach()
    travel = getattr(model, 'travel_gait_enabled', False)
    no_windows = getattr(model, 'toe_heel_no_lift_windows', False)
    names = active_names(travel, no_windows)
    sums = {k: x.sum()*0 for k in names}
    count = 0
    time = model.time_weight(t)
    for b, start, end in segments(data['frame_valid']):
        sl = slice(start, end)
        path = gait.alignment_path(p[b, sl], g[b, sl], model.gait_alignment_band, model.motion_fps)
        values = sequence_terms(p[b, sl], gait.retime(g[b, sl], path), model.motion_fps,
                                no_lift_windows=no_windows)
        values['gait_chain_rotation'] = ((r[b, sl]-gait.retime(gr[b, sl], path))/.25).square().mean()
        if travel:
            added, _ = travel_gait.sequence_terms(w[b, sl], floor[b, sl], model.motion_fps,
                model.travel_gait_settings, include_ground_penalties=False,
                include_launch_bootstrap=not no_windows)
            values.update({k: v for k, v in added.items() if k in sums})
        weight = (end-start)*time[b]
        count += end-start
        for k, value in values.items():
            sums[k] += value*weight
    gains = dict(zip(NAMES, model.toe_heel_gains))
    gains['gait_chain_rotation'] = model.gait_chain_gain/3
    if travel:
        gains.update(zip(travel_gait.LOSS_NAMES, model.travel_gait_gains))
    return {k+'_loss': value/max(count, 1)*gains[k]*model.toe_heel_total_scale for k, value in sums.items()}


@torch.no_grad()
def metrics(model, native, target_native, data, prefix=''):
    """Best selection uses the active objective and the same floor reference."""
    from mix.motion.gait import joint_gait as gait
    from mix.motion.gait import travel_gait
    p, g, w, floor = geometry(model, native, target_native, data)
    no_windows = getattr(model, 'toe_heel_no_lift_windows', False)
    sums = {};count = 0
    for b, start, end in segments(data['frame_valid']):
        sl = slice(start, end);n = end-start
        path = gait.alignment_path(p[b, sl], g[b, sl], model.gait_alignment_band, model.motion_fps)
        target = gait.retime(g[b, sl], path)
        terms = sequence_terms(p[b, sl], target, model.motion_fps, no_lift_windows=no_windows)
        score = sum(terms[k]*gain for k, gain in zip(NAMES, model.toe_heel_gains))
        row = {k: float(v) for k, v in terms.items()}
        error = (p[b, sl][:, FOOT, 1]-target[:, FOOT, 1]).abs()
        row.update(toe_ground_height_mae_cm=float(error[:, [0, 1, 3, 4]].mean()*100),
                   heel_ground_height_mae_cm=float(error[:, [2, 5]].mean()*100))
        if getattr(model, 'travel_gait_enabled', False) and n >= 2*model.travel_gait_settings.persistence_frames:
            travel, detail = travel_gait.sequence_terms(w[b, sl], floor[b, sl], model.motion_fps,
                model.travel_gait_settings, include_ground_penalties=False,
                include_launch_bootstrap=not no_windows)
            hard = travel_gait.strict_events(w[b, sl], floor[b, sl], model.motion_fps, model.travel_gait_settings)
            interval_error = max(hard['minimum_steps']-hard['effective_steps'], 0)+max(hard['effective_steps']-hard['maximum_steps'], 0)
            score += sum(travel[k]*gain for k, gain in zip(travel_gait.LOSS_NAMES, model.travel_gait_gains))+interval_error**2
            row.update(travel_effective_steps=hard['effective_steps'],travel_soft_steps=float(detail['effective_steps']),
                       travel_step_interval_error=interval_error,travel_minimum_steps=hard['minimum_steps'],
                       travel_maximum_steps=hard['maximum_steps'],travel_distance_m=hard['distance_m'])
        row['walk_coordination_score'] = float(score*model.toe_heel_total_scale)
        row['gait_real_exchanges'] = len(gait.exchange_trace(p[b, sl][:, 7, 2]-p[b, sl][:, 8, 2]))
        row['gait_GT_exchanges'] = len(gait.exchange_trace(g[b, sl][:, 7, 2]-g[b, sl][:, 8, 2]))
        for k, value in row.items():sums[k] = sums.get(k, 0.)+value*n
        count += n
    if not count:return {prefix+'walk_coordination_score': 0.}
    return {prefix+k: value/count for k, value in sums.items()}
