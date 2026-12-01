import math

import torch

import torch.nn.functional as F

from mix.motion.gait.locomotion import world_points

DEFAULTS = dict(clearance_m=.01, reach_fraction=.95, palm_extension_m=.08,
                reach_tolerance_m=.01, error_scale_m=.05,
                clearance_weight=8., reach_weight=4.,
                severe_depth_m=.05, severe_scale_m=.05, severe_gain=0.,
                reach_requires_clearance=False, preserve_spacing=False,
                preserve_arm_workspace=False, object_standoff_weight=0.,
                plan_object_standoff_weight=0., object_standoff_tolerance_m=.03,
                object_standoff_scale_m=.10)

LOSS_NAMES = ('root_body_clearance', 'root_contact_reach', 'root_object_standoff',
              'plan_root_object_standoff')

def init_root_workspace(model, config):
    model.root_workspace_enabled = bool(getattr(config, 'root_workspace_enabled', False))
    model.root_workspace_settings = dict(DEFAULTS)
    settings = getattr(config, 'root_workspace_settings', {})
    if set(settings)-set(DEFAULTS):
        raise ValueError('Unknown root workspace settings')
    model.root_workspace_settings.update(settings)
    cfg = model.root_workspace_settings
    if not all(math.isfinite(v) and v >= 0 for v in cfg.values()):
        raise ValueError('Invalid root workspace settings')
    if not 0 < cfg['reach_fraction'] <= 1 or min(cfg['error_scale_m'],cfg['severe_scale_m'],
                                                cfg['object_standoff_scale_m']) <= 0:
        raise ValueError('Invalid root reach fraction/scale')
    if model.root_workspace_enabled:
        if not model.generated_spacing_enabled:
            raise ValueError('Root workspace requires the generated spacing route')
        from mix.motion.objectives.object_penetration import body_region_indices
        ids, groups = body_region_indices(model.smpl.model,
            int(getattr(config, 'training_body_collision_points_per_region', 128)),
            model.object_penetration_wrist_exclusion_radius_m)
        # Pelvis/torso/clavicles and both thighs. Arms/hands keep their own losses.
        model.register_buffer('root_workspace_vertices', ids[groups < 3], persistent=False)

def fine_geometry(data):
    from mix.motion.objectives.training_collision import FIELDS, PREFIX
    if PREFIX+'collision_grid' not in data:
        return data
    return dict(data, **{key: data[PREFIX+key] for key in FIELDS})

def cost(error, scale):
    normalized = error/scale
    return F.smooth_l1_loss(normalized, torch.zeros_like(normalized), beta=1.,
                            reduction='none') + .05*normalized.square()

@torch.no_grad()
def horizontal_escape(body, recovery, data, clearance):
    """Give a horizontal escape cue when a seat/top only has a Y normal.

Use at most one offending point per frame, selected by penetration depth.
Probe four WORLD-horizontal rays against the same cached field and refine the
nearest safe hit. The endpoint is a detached local target, not a root snap.
This avoids a zero horizontal gradient underneath a flat surface while never
using height or heading to evade a root-position error.
"""
    from mix.motion.gait.generated_spacing import spacing_distance
    from utils.hand_geometry import motion_frame, transform_points
    rotation = motion_frame(data)[..., :3, :3]
    normal = torch.einsum('btij,btnj->btni', rotation, recovery['normal'])
    eligible = recovery['active'] & recovery['known'] & (normal[..., [0,2]].norm(dim=-1) < .2)
    active = eligible.any(-1)
    if not active.any():
        return recovery['target'], active
    depth = torch.where(eligible, clearance-recovery['signed'], -1.)
    index = depth.argmax(-1)
    point = body.detach().gather(2, index[..., None, None].expand(-1,-1,1,3))
    directions = body.new_tensor([[1.,0.,0.],[-1.,0.,0.],[0.,0.,1.],[0.,0.,-1.]])
    local = torch.einsum('btji,nj->btni', rotation, directions)
    # A final point beyond the object's bounding sphere guarantees a safe
    # finite endpoint even for large objects. Coordinates remain metric.
    center = ((data['collision_lo']+data['collision_hi'])/2)[:,None,None].expand_as(point)
    center = transform_points(center, data['obj_pose'], motion_frame(data))
    radius = ((data['collision_hi']-data['collision_lo'])/2).norm(dim=-1)[:,None,None]
    far = (point-center).norm(dim=-1)+radius+clearance+.02
    fixed = body.new_tensor([.02,.04,.08,.12,.20,.30,.45,.65,.90,1.20])
    distances = torch.cat((torch.minimum(fixed[None,None], far), far), -1)
    candidates = point[...,None,:]+local[...,None,:]*distances[:,:,None,:,None]
    signed, known = spacing_distance(candidates.flatten(2,3), data)
    # Starting inside reliable geometry: only a reliable exterior ends a ray.
    safe = known & (signed >= clearance)
    count = distances.shape[-1]
    scores = distances[:,:,None].expand(-1,-1,4,-1).flatten(2).masked_fill(~safe, float('inf'))
    chosen = scores.argmin(-1)
    upper = scores.gather(-1, chosen[...,None])
    found = torch.isfinite(upper[...,0])
    direction = local.gather(2, (chosen//count)[...,None,None].expand(-1,-1,1,3))
    previous = (chosen%count-1).clamp_min(0)
    lower = distances.gather(-1, previous[...,None])
    lower = torch.where((chosen%count==0)[...,None], 0., lower)
    upper = torch.where(found[...,None], upper, far)
    for _ in range(6):
        mid = (lower+upper)/2
        signed, known = spacing_distance(point+direction*mid[...,None], data)
        safe = known & (signed >= clearance)
        upper = torch.where(safe, mid, upper)
        lower = torch.where(safe, lower, mid)
    target = recovery['target'].clone()
    old = target.gather(2,index[...,None,None].expand(-1,-1,1,3))
    active &= found
    replacement = torch.where(active[...,None,None], point+direction*upper[...,None], old)
    target.scatter_(2,index[...,None,None].expand(-1,-1,1,3),replacement)
    return target, active

def values(model, x, vertices, native, data):
    from mix.motion.gait.generated_spacing import position_scoped_geometry, spacing_distance
    from mix.motion.gait.hand_recovery import surface_recovery
    cfg = model.root_workspace_settings
    body, joints = position_scoped_geometry(
        x, vertices[:, :, model.root_workspace_vertices], native, data)
    fine = fine_geometry(data)
    recovery = surface_recovery(body, fine, torch.zeros_like(body),
                                cfg['clearance_m'], distance_query=spacing_distance)
    target, escape = horizontal_escape(body, recovery, fine, cfg['clearance_m'])
    residual = (body-target).norm(dim=-1)
    clearance_cost = cost(residual, cfg['error_scale_m'])
    if cfg.get('severe_gain',0.) > 0:
        # Reliable deep intersections only. The escape displacement supplies
        # a live WORLD-horizontal root gradient even beneath a flat chair seat.
        severe=(recovery['known'] & (recovery['signed'].detach() < -cfg['severe_depth_m'])).to(body)
        clearance_cost=clearance_cost+cfg['severe_gain']*severe*(
            F.relu(residual-cfg['severe_depth_m'])/cfg['severe_scale_m']).square()
    # Worst point prevents dilution; mean still trains the other intersections.
    clearance = clearance_cost.amax(-1)+clearance_cost.mean(-1)
    shoulders, elbows, wrists = (joints[:, :, list(ids)] for ids in ((16,17),(18,19),(20,21)))
    length = ((shoulders-elbows).norm(dim=-1)+(wrists-elbows).norm(dim=-1)
              + cfg['palm_extension_m']).detach()
    reach_limit = length*cfg['reach_fraction']+cfg['reach_tolerance_m']
    target = world_points(data['contact_points'].squeeze(2).detach(), data).detach()
    distance = (world_points(shoulders, data)-target).norm(dim=-1)
    excess = F.relu(distance-reach_limit)
    return dict(clearance_cost=clearance, reach_cost=cost(excess, cfg['error_scale_m']),
                body_signed_distance=recovery['signed'], body_sign_known=recovery['known'],
                clearance_deficit_m=torch.relu(cfg['clearance_m']-torch.where(
                    recovery['known'], recovery['signed'], recovery['signed'].abs())),
                reach_excess_m=excess.detach(),
                horizontal_escape=escape, shoulder_distance_m=distance.detach(), reach_limit_m=reach_limit)

def standoff_deficit(generated, target_native, data, tolerance):
    """Only penalize entering the GT side's horizontal root safety band."""
    reference = world_points(target_native[:, :, :1].detach(), data)[:, :, 0, [0, 2]]
    center_local = (data['collision_lo'] + data['collision_hi']) / 2
    pose = data['obj_pose']
    center = (pose[..., :3, :3] @ center_local[:, None, :, None]).squeeze(-1)
    center = (center + pose[..., :3, 3])[..., [0, 2]].detach()
    direction = reference - center
    distance = direction.norm(dim=-1)
    unit = direction / distance.clamp_min(1e-6)[..., None]
    deficit = torch.relu(distance - tolerance - ((generated[..., [0, 2]] - center) * unit).sum(-1))
    return torch.where(distance > .05, deficit, torch.zeros_like(deficit))

def object_standoff(model, x, native, target_native, data):
    """Generated-root version, with gradients restricted to horizontal translation."""
    from mix.motion.gait.generated_spacing import position_scoped_geometry
    _, root = position_scoped_geometry(x, native[:, :, :1], native[:, :, :1], data)
    generated = world_points(root, data)[:, :, 0]
    return standoff_deficit(generated, target_native, data,
                            model.root_workspace_settings['object_standoff_tolerance_m'])

def plan_object_standoff(model, target_native, data):
    return standoff_deficit(model.last_motion_plan['position'], target_native, data,
                            model.root_workspace_settings['object_standoff_tolerance_m'])

def losses(model, x, vertices, native, data, t, target_native=None):
    result = values(model, x, vertices, native, data)
    frame = data['frame_valid'].to(x)
    contact = data['contact_valid'].squeeze(2).detach().to(x)*frame[..., None]
    time = model.time_weight(t)
    def reduce(value, mask):
        weight = time.reshape(len(x), *([1]*(value.ndim-1)))
        return (value*mask*weight).sum()/mask.sum().clamp_min(1)
    cfg = model.root_workspace_settings
    reach_cost=result['reach_cost']
    if cfg['reach_requires_clearance']:
        safe=(result['clearance_deficit_m'].amax(-1)<=0).to(reach_cost).detach()
        reach_cost=reach_cost*safe[...,None]
    output = dict(root_body_clearance_loss=reduce(result['clearance_cost'], frame)*cfg['clearance_weight'],
                  root_contact_reach_loss=reduce(reach_cost, contact)*cfg['reach_weight'])
    if cfg['object_standoff_weight'] > 0 and target_native is not None:
        deficit = object_standoff(model, x, native, target_native, data)
        output['root_object_standoff_loss'] = reduce(
            cost(deficit, cfg['object_standoff_scale_m']), frame) * cfg['object_standoff_weight']
    else:
        output['root_object_standoff_loss'] = x.sum() * 0
    if cfg['plan_object_standoff_weight'] > 0 and target_native is not None:
        deficit = plan_object_standoff(model, target_native, data)
        output['plan_root_object_standoff_loss'] = reduce(
            cost(deficit, cfg['object_standoff_scale_m']), frame) * cfg['plan_object_standoff_weight']
    else:
        output['plan_root_object_standoff_loss'] = x.sum() * 0
    return output
