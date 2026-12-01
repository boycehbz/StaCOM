import math

import torch

import torch.nn.functional as F

from mix.motion.gait.spacing import prepare_targets, outside_band

from utils.hand_geometry import motion_frame, transform_points

from mix.motion.gait.locomotion import world_points

from mix.motion.gait.hand_recovery import surface_recovery

DEFAULTS = dict(generated_torso_spacing_weight=10., generated_arm_workspace_weight=15.)

def init_generated_spacing(model, config):
    model.generated_spacing_enabled = bool(getattr(config, 'generated_spacing_enabled', False))
    from mix.motion.gait.root_workspace import init_root_workspace, LOSS_NAMES
    init_root_workspace(model, config)
    for name, default in DEFAULTS.items():
        value = float(getattr(config, name, default))
        if not math.isfinite(value) or value < 0:
            raise ValueError(name)
        setattr(model, name, value)
    if model.generated_spacing_enabled:
        if not model.spacing_enabled:
            raise ValueError('Generated spacing requires cached GT spacing targets')
        if model.root_workspace_enabled:
            model.posture_loss_names += LOSS_NAMES
            if model.root_workspace_settings['preserve_spacing']:
                model.posture_loss_names += ('generated_torso_spacing', 'generated_arm_workspace')
            elif model.root_workspace_settings['preserve_arm_workspace']:
                model.posture_loss_names += ('generated_arm_workspace',)
        else:
            model.posture_loss_names += ('generated_torso_spacing', 'generated_arm_workspace')
    from mix.motion.gait.unified_body_spacing import init
    init(model, config)

def spacing_distance(points, data):
    """Continuous SDF extension outside the cached grid.

    Boundary distance plus distance to that boundary is an approximate upper
    bound, not an exact mesh distance. It avoids the old drop to zero distance
    when crossing the padded grid box. GT and predictions use this same field.
    """
    local = transform_points(points, motion_frame(data), data['obj_pose'])
    lo, hi = data['collision_lo'][:, None, None], data['collision_hi'][:, None, None]
    normalized = 2*(local-lo)/(hi-lo)-1
    sampled = F.grid_sample(data['collision_grid'], normalized.clamp(-1, 1)[:, :, None],
                            align_corners=True, padding_mode='border', mode='bilinear')
    sampled = sampled[:, :, :, 0, :].transpose(1, 2)
    signed = sampled[:, :, 0]*data['collision_scale'][:, None, None]
    outside = (normalized.abs()>1).any(-1)
    offset = (torch.relu(lo-local)+torch.relu(local-hi)).norm(dim=-1)
    signed = torch.where(outside, signed.clamp_min(0)+offset, signed)
    return signed, (sampled[:, :, 1]>.99)|outside

@torch.no_grad()
def generated_targets(model, gt, target_native, data):
    if '_generated_spacing_targets' not in data:
        cached = prepare_targets(model, gt, target_native, data)
        signed, known = spacing_distance(cached['torso'], data)
        gap = signed.amin(-1)
        # Reuse cached GT geometry and masks, but recompute bands with the
        # same continuous field as predictions. No additional SMPL decode.
        data['_generated_spacing_targets'] = dict(cached,
            torso_lower=(gap-model.spacing_torso_margin_m).clamp_min(0),
            torso_upper=gap.clamp_min(0)+model.spacing_torso_margin_m,
            torso_valid=cached['torso_valid']&known.all(-1),gt_clearance=gap)
    return data['_generated_spacing_targets']

def position_scoped_geometry(x, vertices, native, data):
    """Reuse decoded geometry exactly; expose only horizontal translation.

    Work in world axes so changing the coordinate frame does not turn a
    horizontal position correction into a height or rotation correction.
    """
    rotation = motion_frame(data)[..., :3, :3].detach()
    translation = x[..., 322:325]
    delta = translation - translation.detach()
    world_delta = torch.einsum('btij,btj->bti', rotation, delta)
    horizontal = world_delta * x.new_tensor([1., 0., 1.])
    local_delta = torch.einsum('btji,btj->bti', rotation, horizontal)
    return (vertices.detach() + local_delta[..., None, :],
            native.detach() + local_delta[..., None, :])

def generated_values(model, x, vertices, native, data, targets):
    torso, shoulders = position_scoped_geometry(
        x, vertices[:, :, model.sparse_torso.ids], native[:, :, [16, 17]], data)
    signed, known = spacing_distance(torso, data)
    # Reliable interior vertices get outward targets. Unknown signs receive
    # two-sided surface clearance only, never a fabricated inside label.
    recovery = surface_recovery(torso, data, torch.zeros_like(torso), targets['torso_lower'][..., None],
                                distance_query=spacing_distance)
    near = recovery['error'].amax(-1) + recovery['error'].mean(-1)
    conservative = torch.where(known, signed, -signed.abs())
    clearance = conservative.amin(-1)
    far = torch.relu(clearance-targets['torso_upper']).square()
    # Only the closest torso point has to stay near the object. Applying the
    # upper bound to every surface point would squeeze the whole torso to it.
    shoulder_distance = (world_points(shoulders, data)-targets['target'].detach()).norm(dim=-1)
    arm = outside_band(shoulder_distance, targets['arm_lower'], targets['arm_upper'])
    return dict(torso_error=near+far, arm_error=arm, clearance=clearance,
                shoulder_distance=shoulder_distance, known=known.all(-1))

def generated_spacing_losses(model, x, gt, data, t, vertices, native, target_native):
    if not getattr(model, 'generated_spacing_enabled', False):
        return {}
    if vertices is None or native is None:
        raise ValueError('Generated spacing requires the shared decoded geometry')
    from mix.motion.gait import unified_body_spacing
    if unified_body_spacing.enabled(model):
        return unified_body_spacing.losses(model,x,gt,data,t,vertices,native,target_native)
    if (getattr(model, 'root_workspace_enabled', False)
            and not (model.root_workspace_settings['preserve_spacing']
                     or model.root_workspace_settings['preserve_arm_workspace'])):
        from mix.motion.gait.root_workspace import losses
        return losses(model, x, vertices, native, data, t, target_native)
    targets = generated_targets(model, gt, target_native, data)
    values = generated_values(model, x, vertices, native, data, targets)
    frame = data['frame_valid']
    torso_mask = targets['torso_valid'] * frame
    arm_mask = targets['arm_valid'] * frame[..., None] * data['contact_valid'].squeeze(2)
    if getattr(model, 'root_workspace_enabled', False):
        arm_mask = arm_mask * (values['clearance'] >= model.root_workspace_settings['clearance_m'])[..., None].detach()
    time = model.time_weight(t)
    def reduce(value, mask):
        weight = time.reshape(len(x), *([1] * (value.ndim-1)))
        return (value*mask*weight).sum()/mask.sum().clamp_min(1)
    result = {}
    if not getattr(model, 'root_workspace_enabled', False) or model.root_workspace_settings['preserve_spacing']:
        result['generated_torso_spacing_loss'] = reduce(values['torso_error'], torso_mask)*model.generated_torso_spacing_weight
    result['generated_arm_workspace_loss'] = reduce(values['arm_error'], arm_mask)*model.generated_arm_workspace_weight
    if getattr(model, 'root_workspace_enabled', False):
        from mix.motion.gait.root_workspace import losses
        result.update(losses(model, x, vertices, native, data, t, target_native))
    return result
