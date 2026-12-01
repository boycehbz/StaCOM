import math

import torch

from torch.nn import functional as F

from mix.motion.objectives.raw_constraints import reduce_channels, robust

from mix.motion.gait.locomotion import world_points

EXTRA = ('v44_support_plane_loss', 'v44_support_heading_loss',
         'v44_foot_turn_loss', 'v44_swing_excursion_loss')

SETTINGS = dict(transition_frames=2, pitch_limit_deg=12., roll_limit_deg=12.,
                support_speed_mps=.20, yaw_step_allowance_deg=2.,
                swing_corridor_m=.10, swing_reverse_allowance_m=.02)

def features(markers):
    """B,T,2,3,3: big toe, small toe, heel. Ratios avoid atan2(0,0)."""
    front = markers[..., :2, :].mean(-2)
    forward = front-markers[..., 2, :]
    side = markers[..., 0, :]-markers[..., 1, :]
    length = forward.norm(dim=-1).clamp_min(.04)
    width = side.norm(dim=-1).clamp_min(.02)
    heading = F.normalize(forward[..., [0, 2]], dim=-1, eps=1e-6)
    return dict(center=markers.mean(-2), heading=heading,
                pitch=forward[..., 1]/length, roll=side[..., 1]/width)

def erode(mask, radius=2):
    n = mask.shape[1]
    padded = F.pad(mask.transpose(1, 2), (radius, radius))
    return torch.stack([padded[..., i:i+n] for i in range(2*radius+1)]).amin(0).transpose(1, 2)

@torch.no_grad()
def targets(data, fps=15.):
    world = world_points(data['native_joints'], data)
    markers = world[:, :, 60:66].reshape(*world.shape[:2], 2, 3, 3)
    feature = features(markers)
    stance = data['v2_teacher_stance']*data['frame_valid'][..., None]
    gate = erode(stance, SETTINGS['transition_frames'])
    speed = torch.diff(feature['center'][..., [0, 2]], dim=1).norm(dim=-1)*fps
    speed = F.pad(speed, (0, 0, 1, 0))
    # Do not force flat support on a genuine rolling/pivoting foot. Keep
    # stationary but tilted GT eligible so bad recorded tilts cannot exempt
    # the very pose the absolute support-plane objective is correcting.
    gate *= (speed < SETTINGS['support_speed_mps']).to(gate)
    turning = F.pad(torch.diff(feature['heading'], dim=1).norm(dim=-1), (0, 0, 1, 0))
    rolling = F.pad(torch.diff(feature['pitch'], dim=1).abs(), (0, 0, 1, 0))
    gate *= ((turning < .06) & (rolling < .04)).to(gate)
    return dict(world=world, markers=markers, feature=feature, support=gate)

def _swing_excursion(predicted, teacher, data):
    """Bound late reverse motion relative to the real event's own travel.

Works for forward/backward/sideways steps. GT path allowance preserves a
legitimate curved path; no global 'forward-only' rule or synthetic new step.
"""
    total, weights = predicted.new_zeros(predicted.shape[:3]), predicted.new_zeros(predicted.shape[:3])
    starts, ends = data['event_target_start'].long(), data['event_target_end'].long()
    sides = data['event_target_side'].long()
    clock = torch.arange(predicted.shape[1], device=predicted.device)[None, :, None]
    b = torch.arange(predicted.shape[0], device=predicted.device)[:, None]
    exists = torch.arange(starts.shape[-1], device=predicted.device)[None] < data['event_target_count'][:, None]
    complete = exists & (starts >= 0) & (ends < data['frame_valid'].sum(1, keepdim=True)) & (ends-starts >= 3)
    if 'event_target_censored' in data:
        complete &= ~data['event_target_censored'].bool().any(-1)
    s, e = starts.clamp(0, predicted.shape[1]-1), ends.clamp(0, predicted.shape[1]-1)
    a, z = teacher[b, s, sides], teacher[b, e, sides]
    delta = z-a
    length = delta.norm(dim=-1)
    direction = F.normalize(delta, dim=-1, eps=1e-6)
    complete &= length >= .05
    for side in (0, 1):
        active = complete & (sides == side)
        inside = (clock > starts[:, None]) & (clock <= ends[:, None]) & active[:, None]
        p = predicted[:, :, side, None]-a[:, None]
        g = teacher[:, :, side, None]-a[:, None]
        along = (p*direction[:, None]).sum(-1)
        gt_along = (g*direction[:, None]).sum(-1)
        # Tube around the endpoint segment, enlarged by the real curved path.
        closest = a[:, None]+along.clamp_min(0).minimum(length[:, None])[..., None]*direction[:, None]
        gtclosest = a[:, None]+gt_along.clamp_min(0).minimum(length[:, None])[..., None]*direction[:, None]
        distance = (predicted[:, :, side, None]-closest).norm(dim=-1)
        gtdistance = (teacher[:, :, side, None]-gtclosest).norm(dim=-1)
        cost = robust(F.relu(distance-gtdistance-SETTINGS['swing_corridor_m'])/.05)
        progress = torch.diff(along, dim=1)
        gtprogress = torch.diff(gt_along, dim=1)
        late = clock[:, 1:] >= ((starts+ends)/2)[:, None]
        reverse = F.relu(-progress-F.relu(-gtprogress)-SETTINGS['swing_reverse_allowance_m'])/.025
        cost = cost + F.pad(robust(reverse)*late, (0, 0, 1, 0))
        total[:, :, side] = (cost*inside).sum(-1)
        weights[:, :, side] = inside.any(-1).to(weights)
    return reduce_channels(total, weights)

def losses(model, motion, state, data):
    target = targets(data, model.motion_fps)
    pred = features(state['foot_markers'])
    truth, gate, valid = target['feature'], target['support'], data['frame_valid']
    # Feet on level ground should not be balanced on an extreme toe/heel/edge.
    pitch = robust(F.relu(pred['pitch'].abs()-math.sin(math.radians(12.)))/.10)
    roll = robust(F.relu(pred['roll'].abs()-math.sin(math.radians(12.)))/.10)
    plane = 3*reduce_channels(pitch+roll, gate)
    heading_cost, turn_cost = [], []
    for lag in (1, 3):
        if valid.shape[1] <= lag:
            continue
        support = torch.stack([gate[:, i:gate.shape[1]-lag+i] for i in range(lag+1)]).amin(0)
        movement = (pred['heading'][:, lag:]-pred['heading'][:, :-lag]).norm(dim=-1)
        # Small net stance adjustment allowed; no per-frame noisy GT teacher.
        heading_cost.append(reduce_channels(robust(F.relu(movement-.035*lag)/(.06*lag)), support))
    if valid.shape[1] > 2:
        acceleration = torch.diff(pred['heading'], n=2, dim=1).norm(dim=-1)
        allowance = torch.diff(truth['heading'], n=2, dim=1).norm(dim=-1).clamp_max(.08)
        mask = valid[:, 2:]*valid[:, 1:-1]*valid[:, :-2]
        turn_cost.append(reduce_channels(robust(F.relu(acceleration-allowance-.04)/.08), mask))
    zero = motion.sum()*0
    heading = 2*torch.stack(heading_cost).mean() if heading_cost else zero
    turn = torch.stack(turn_cost).mean() if turn_cost else zero
    # Ground-plane trajectory: a knee bend is not itself a backwards step.
    swing = _swing_excursion(pred['center'][..., [0, 2]], truth['center'][..., [0, 2]], data)
    return dict(zip(EXTRA, (plane, heading, turn, swing)))
