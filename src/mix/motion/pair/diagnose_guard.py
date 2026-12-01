import torch

def rejection_details(trial, reference, frame):
    details = []
    def record(name, measured, limit):
        for actor in range(len(frame)):
            if bool((measured[actor] > limit[actor]).any()):
                details.append(dict(actor=actor, criterion=name,
                    measured=measured[actor].detach().cpu().tolist(),
                    limit=limit[actor].detach().cpu().tolist()))
    def peak(v):
        return torch.where(frame > .5, v, 0.).amax(1)
    def average(v):
        return (v * frame).sum(1) / frame.sum(1).clamp_min(1)
    for key, peak_slack, mean_slack in [('floor', .005, .003), ('gap', .005, .003),
            ('collision', .005, .003), ('actual_reach', .01, .005),
            ('v5_pair_depth', .003, .001)]:
        record(key + '_peak', peak(trial[key]), peak(reference[key]) + peak_slack)
        record(key + '_mean', average(trial[key]), average(reference[key]) + mean_slack)
    record('foot_tilt_peak', peak(trial['v5_foot_tilt']),
           peak(reference['v5_foot_tilt']).clamp_min(35.) + 2.)
    record('foot_tilt_mean', average(trial['v5_foot_tilt']), average(reference['v5_foot_tilt']) + 1.)
    for key in ('root_acceleration', 'joint_acceleration', 'angular_acceleration'):
        mask = trial['triple'][..., None]
        if not mask.shape[1]:
            continue
        a, b = trial[key], reference[key]
        record(key + '_mean', (a * mask).sum(1) / mask.sum(1).clamp_min(1),
               (b * mask).sum(1) / mask.sum(1).clamp_min(1) * 1.05 + .1)
        record(key + '_peak', torch.where(mask > .5, a, 0.).amax(1),
               torch.where(mask > .5, b, 0.).amax(1) * 1.10 + 1.)
    return details
