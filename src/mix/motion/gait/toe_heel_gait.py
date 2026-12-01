"""Separate toe/heel trajectories and coherent leg swing, without sole minima.

Reuse joint_gait's one detached, bilateral monotone correspondence. Every
valid frame participates. Geometry is decoded by leg_native, so shape, root
and upper-body OUTPUT channels remain detached. No stance labels are used.
"""
import torch
import torch.nn.functional as F

LOSS_NAMES = ('toe_heel_height', 'toe_heel_pitch', 'leg_forward_swing')
FOOT = (60, 61, 62, 63, 64, 65)
CHAIN = (4, 5, 7, 8, 10, 11, 60, 61, 62, 63, 64, 65)


def init(model, config):
    model.toe_heel_enabled = bool(getattr(config, 'toe_heel_enabled', False))
    model.toe_heel_objective_version = getattr(config, 'toe_heel_objective_version', 'separate_v1')
    model.toe_heel_no_lift_windows = bool(getattr(config, 'toe_heel_no_lift_windows', False))
    if model.toe_heel_objective_version not in ('separate_v1', 'integrated_v2', 'root_step_v1', 'root_step_v2', 'root_step_v3', 'root_step_v4', 'root_step_v5'):
        raise ValueError('Unknown toe/heel objective version')
    if model.toe_heel_no_lift_windows and model.toe_heel_objective_version != 'integrated_v2':
        raise ValueError('No-lift-window mode requires integrated_v2')
    model.toe_heel_total_scale = float(getattr(config, 'toe_heel_total_scale', 1.))
    if not torch.isfinite(torch.tensor(model.toe_heel_total_scale)) or model.toe_heel_total_scale <= 0:
        raise ValueError('Invalid toe/heel total scale')
    if model.toe_heel_objective_version == 'integrated_v2' and not model.toe_heel_enabled:
        raise ValueError('Integrated objective requires explicit toe/heel enablement')
    model.toe_heel_gains = tuple(float(getattr(config, name+'_gain', default))
                                for name, default in zip(LOSS_NAMES, (4., 2., 4.)))
    if any(not torch.isfinite(torch.tensor(x)) or x < 0 for x in model.toe_heel_gains):
        raise ValueError('Invalid toe/heel gains')
    if model.toe_heel_enabled:
        if model.toe_heel_objective_version in ('root_step_v1','root_step_v2','root_step_v3','root_step_v4','root_step_v5'):
            from mix.motion.gait.root_step_gait import init
            init(model, config)
            return
        model.locomotion_loss_names += LOSS_NAMES
        if model.toe_heel_objective_version == 'integrated_v2':
            from mix.motion.gait.joint_gait import LOSS_NAMES as old_names
            # Rotation is a distinct articulation target. Old position,
            # velocity, peak, ground-sequence and relative-heel copies retire.
            model.locomotion_loss_names = tuple(n for n in model.locomotion_loss_names
                if n not in old_names or n == 'gait_chain_rotation')
            if model.toe_heel_no_lift_windows:
                model.locomotion_loss_names = tuple(n for n in model.locomotion_loss_names
                    if n != 'gait_step_launch')


def sequence_terms(pred, aligned_gt, fps=30.):
    """Pelvis-relative points in detached horizontal body coordinates (Y up).

    Big toe, small toe and heel are separate targets on each foot. Their
    heights are never collapsed to a minimum. Ground collision is a separate
    existing objective. GT timing is already retimed consistently for both
    feet and the entire leg chain by the caller.
    """
    from mix.motion.gait.joint_gait import smooth, difference
    target = aligned_gt.detach()
    zero = pred.sum()*0
    if len(pred) < 2:
        height = ((pred[:, FOOT, 1]-target[:, FOOT, 1])/.03).square().mean()
        return dict(zip(LOSS_NAMES, (height, zero, zero)))
    h, gh = pred[:, FOOT, 1], target[:, FOOT, 1]
    # Continuous rise/fall emphasis; no frame is selected out of supervision.
    speed = difference(smooth(gh), fps)
    emphasis = 1.+2.*(speed.abs()/.25).clamp(max=1.)
    height = (((h-gh)/.03).square()*emphasis).sum()/emphasis.sum()
    height = height+.25*((difference(h, fps)-difference(gh, fps))/.3).square().mean()
    # Separate per-landmark amplitude, not the minimum over the whole foot.
    amplitudes = []
    for length in (24, 48):
        length = min(length, len(h))
        starts = list(range(0, len(h)-length+1, max(1, length//2)))
        if starts[-1] != len(h)-length:
            starts.append(len(h)-length)
        for start in starts:
            a, b = smooth(h[start:start+length]), smooth(gh[start:start+length])
            amplitudes.append(.5*(((a.amax(0)-b.amax(0))/.03).square().mean()
                                   +((a.amin(0)-b.amin(0))/.03).square().mean()))
    height = height+.5*torch.stack(amplitudes).mean()

    foot, gtfoot = h.reshape(-1, 2, 3), gh.reshape(-1, 2, 3)
    # Compare BOTH toe-to-heel height differences, retaining genuine GT
    # heel-first landing and toe-off. No all-frame "toe must be lower" rule.
    tilt = foot[..., :2]-foot[..., 2:3]
    gt_tilt = gtfoot[..., :2]-gtfoot[..., 2:3]
    pitch = ((tilt-gt_tilt)/.025).square().mean()
    pitch = pitch+.5*(F.relu((tilt-gt_tilt).abs()-.01)/.025).square().mean()
    pitch = pitch+.25*((difference(tilt, fps)-difference(gt_tilt, fps))/.25).square().mean()

    chain, gtchain = pred[:, CHAIN], target[:, CHAIN]
    front, gtfront = chain[..., 2], gtchain[..., 2]
    forward = ((front-gtfront)/.08).square().mean()
    forward = forward+.25*((difference(front, fps)-difference(gtfront, fps))/.6).square().mean()
    # Train both forward and backward excursion. Sideways movement cannot
    # satisfy this target, since the forward coordinate is used explicitly.
    for quantile in (.1, .9):
        forward = forward+.25*((torch.quantile(front, quantile, dim=0)
                                -torch.quantile(gtfront, quantile, dim=0))/.08).square().mean()
    lateral_error = chain[..., 0]-gtchain[..., 0]
    forward = forward+.25*(F.relu(lateral_error.abs()-.03)/.05).square().mean()
    # Penalize excess rapid reversal relative to the same retimed GT curve;
    # never reward simply making all velocity or acceleration zero.
    if len(chain) >= 3:
        acc = torch.diff(chain, n=2, dim=0)*fps**2
        gtacc = torch.diff(smooth(gtchain), n=2, dim=0)*fps**2
        forward = forward+.05*F.smooth_l1_loss(acc/5., gtacc/5., beta=1.)
    return dict(zip(LOSS_NAMES, (height, pitch, forward)))
