import torch

import torch.nn.functional as F

from mix.motion.gait.toe_heel_integrated import segments

from utils.rotation_conversions import axis_angle_to_matrix

VERSION = 'double_leg_chain_v20'

def stance_basis(phases, valid):
    """One variable per stance; quintic interpolation over each swing."""
    b, t, sides = phases.shape
    matrices = []
    for actor in range(b):
        for side in range(sides):
            columns = []
            for _, a, z in segments(valid[actor:actor+1]):
                spans = [(int(x), int(y)) for _, x, y in
                         segments(((phases[actor:actor+1, a:z, side] == 0)
                                   & valid[actor:actor+1, a:z].bool()))]
                spans = [(a+x, a+y) for x, y in spans]
                if not spans:
                    spans = [(a, min(a+1, z)), (max(a, z-1), z)] if z-a > 1 else [(a, z)]
                offset = len(columns)
                for lo, hi in spans:
                    col = valid.new_zeros(t); col[lo:hi] = 1; columns.append(col)
                columns[offset][a:spans[0][0]] = 1
                columns[-1][spans[-1][1]:z] = 1
                for k in range(len(spans)-1):
                    lo, hi = spans[k][1], spans[k+1][0]
                    if hi <= lo:
                        continue
                    u = torch.arange(1, hi-lo+1, device=valid.device, dtype=valid.dtype)/(hi-lo+1)
                    u = u**3*(10+u*(-15+6*u))
                    columns[offset+k][lo:hi] = 1-u
                    columns[offset+k+1][lo:hi] = u
            matrices.append(torch.stack(columns, -1) if columns else valid.new_zeros(t, 1))
    width = max(m.shape[-1] for m in matrices)
    return torch.stack([F.pad(m, (0, width-m.shape[-1])) for m in matrices]).reshape(b, sides, t, width)

def knees_for_heading(native, goals, orientation):
    hip = native[:, :, [1, 2]]
    knee = native[:, :, [4, 5]]
    ankle = native[:, :, [7, 8]]
    delta = goals-hip
    axis = F.normalize(delta, dim=-1)
    upper = (knee-hip).norm(dim=-1, keepdim=True)
    lower = (ankle-knee).norm(dim=-1, keepdim=True)
    reach = delta.norm(dim=-1, keepdim=True).clamp_min(1e-5)
    reach = reach.minimum(upper+lower-.001).maximum((upper-lower).abs()+.001)
    along = (upper.square()+reach.square()-lower.square())/(2*reach)
    forward = orientation[..., :, 2]
    plane = F.normalize(forward-(forward*axis).sum(-1, keepdim=True)*axis, dim=-1)
    radius = (upper.square()-along.square()).clamp_min(1e-8).sqrt()
    return hip+axis*along+plane*radius, plane, radius

def thigh_distance(hips, knees):
    u = torch.linspace(.2, .8, 12, device=hips.device, dtype=hips.dtype)[None, None, None, :, None]
    points = hips[..., None, :]*(1-u)+knees[..., None, :]*u
    return (points[:, :, 0, :, None]-points[:, :, 1, None]).norm(dim=-1).amin((-1, -2))

def plan(native, goals, orientation, up, phases, data, reference):
    """Jointly choose both foot headings with capsule and directional guards."""
    valid = data['frame_valid']
    basis = stance_basis(phases, valid)
    hip = native[:, :, [1, 2]].detach()
    axis = F.normalize(goals-hip, dim=-1)
    ref_hip, ref_knee, ref_ankle = (reference[:, :, ids].detach() for ids in ([1, 2], [4, 5], [7, 8]))
    ref_axis = F.normalize(ref_ankle-ref_hip, dim=-1)
    ref_pole = ref_knee-ref_hip
    ref_pole = ref_pole-(ref_pole*ref_axis).sum(-1, keepdim=True)*ref_axis
    # A straight reference leg has an unreliable bend plane.
    confidence = (ref_pole.norm(dim=-1)/.08).clamp(0, 1)
    ref_pole = F.normalize(ref_pole-(ref_pole*axis).sum(-1, keepdim=True)*axis, dim=-1)
    lateral = F.normalize(hip[:, :, 0]-hip[:, :, 1], dim=-1)
    lateral = F.normalize(lateral-(lateral*up).sum(-1, keepdim=True)*up, dim=-1)
    weights = valid/valid.sum().clamp_min(1)
    sample = torch.linspace(.15, .85, 7, device=native.device)[None, None, None, :, None]
    with torch.enable_grad():
        variable = native.new_zeros(basis.shape[0], 2, basis.shape[-1], requires_grad=True)
        optimizer = torch.optim.Adam([variable], lr=.035)
        for _ in range(240):
            optimizer.zero_grad(set_to_none=True)
            heading = torch.einsum('bstk,bsk->bts', basis, .85*torch.tanh(variable))
            candidate = axis_angle_to_matrix(up[:, :, None]*heading[..., None])@orientation
            knees, pole, radius = knees_for_heading(native, goals, candidate)
            gap = ((knees[:, :, 0]-knees[:, :, 1])*lateral).sum(-1)
            distance = thigh_distance(hip, knees)
            # Per-frame penalties: one person's bad leg cannot cancel another.
            separation = (F.relu(.125-distance)/.02).square()+ (F.relu(.16-gap)/.03).square()
            natural = ((1-(pole*ref_pole).sum(-1))*confidence).mean(-1)
            loss = (weights*(25*separation+2*natural+.15*heading.square().mean(-1))).sum()
            if heading.shape[1] > 2:
                triple = valid[:, :-2]*valid[:, 1:-1]*valid[:, 2:]
                loss = loss+10*(torch.diff(heading, n=2, dim=1).square().mean(-1)*triple).sum()/triple.sum().clamp_min(1)
            if 'collision_grid' in data:
                from utils.distance import query_distance
                pts = torch.cat((hip[..., None, :]*(1-sample)+knees[..., None, :]*sample,
                                 knees[..., None, :]*(1-sample)+goals[..., None, :]*sample), 3).flatten(2, 3)
                dist, reliable = query_distance(pts, data)
                loss = loss+10*(weights*((F.relu(.055-dist)/.03).square()*reliable).mean(-1)).sum()
            loss.backward(); optimizer.step()
        heading = torch.einsum('bstk,bsk->bts', basis, .85*torch.tanh(variable)).detach()
    desired = axis_angle_to_matrix(up[:, :, None]*heading[..., None])@orientation
    knees, _, _ = knees_for_heading(native, goals, desired)
    report = dict(version=VERSION, stance_heading_constant=True,
                  actual_heading_used_for_optimization=True,
                  heading_max_deg_by_actor=(heading.abs().amax((1, 2))*180/torch.pi).tolist(),
                  planned_thigh_distance_min_m_by_actor=thigh_distance(hip, knees).amin(1).tolist(),
                  planned_knee_distance_min_m_by_actor=(knees[:, :, 0]-knees[:, :, 1]).norm(dim=-1).amin(1).tolist())
    return desired, report

@torch.no_grad()
def audit(model, motion, data):
    """Final FK check after ground repair. Capsule proxy, not exact mesh test."""
    from utils.body import native_from_motion
    _, joints = native_from_motion(model, motion, vertices=False)
    distance = thigh_distance(joints[:, :, [1, 2]], joints[:, :, [4, 5]])
    knee = (joints[:, :, 4]-joints[:, :, 5]).norm(dim=-1)
    rows = []
    for actor in range(len(motion)):
        mask = data['frame_valid'][actor] > .5
        d = distance[actor, mask]; k = knee[actor, mask]
        rows.append(dict(actor=actor, thigh_distance_min_m=float(d.min()),
                         thigh_overlap_fraction=float((d < .109).float().mean()),
                         knee_distance_min_m=float(k.min()),
                         passed=bool((d >= .109).all() and (k >= .12).all())))
    return dict(version=VERSION, passed=all(r['passed'] for r in rows), actors=rows,
                scope='bilateral thigh capsule and knee separation; not full anatomical/contact certification')
