import math

import torch

import torch.nn.functional as F

from mix.motion.objectives.raw_constraints import reduce_channels, robust

from mix.motion.objectives.object_penetration import body_region_indices

from utils.distance import query_distance

from utils.body import native_from_motion

VERSION = 'double_root_body_occupancy_v34'

def enable(model, cfg, weight=8.):
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError('root workspace weight must be finite and positive')
    # Match the existing body cache and sampling density; no wrist/arm change.
    if not hasattr(model, 'root_workspace_v34_vertices'):
        ids, groups = body_region_indices(model.smpl.model, 128,
            model.object_penetration_wrist_exclusion_radius_m, extended=False)
        keep = groups < 3
        model.register_buffer('root_workspace_v34_vertices', ids[keep], persistent=False)
        model.register_buffer('root_workspace_v34_groups', groups[keep], persistent=False)
    for owner in (model, cfg):
        owner.root_workspace_v34_enabled = True
        owner.root_workspace_v34_weight = float(weight)
        owner.root_workspace_v34_version = VERSION

def candidate_points(vertices, native_pelvis, plan, frame):
    """Numerically exact placement, gradient only to world horizontal root."""
    horizontal = plan.new_tensor([1., 0., 1.])
    scoped = plan.detach() + (plan-plan.detach())*horizontal
    local = torch.einsum('btji,btj->bti', frame[..., :3, :3], scoped-frame[..., :3, 3])
    return (vertices-native_pelvis[..., None, :]).detach()+local[..., None, :]

def candidate_body(model, motion, data):
    # Native SMPL-X pelvis (joint0), never auxiliary Halpe joint0.
    with torch.no_grad():
        vertices, native = native_from_motion(model, motion.detach())
    return candidate_points(vertices[:,:,model.root_workspace_v34_vertices],
        native[:,:,0], model.last_motion_plan['position'], data['motion_frame'])

def fine_data(data):
    fine = dict(data)
    for key in ('grid', 'lo', 'hi', 'scale', 'watertight'):
        fine['collision_'+key] = data['training_body_collision_'+key]
    return fine

def region_depth(model, motion, data):
    points = candidate_body(model, motion, data)
    signed, reliable = query_distance(points, fine_data(data))
    # Preserve the prior 3mm allowance. Separate regions resolve simultaneous
    # penetrations without expanding the hand clearance or forcing fixed sides.
    depth = F.relu(-signed-.003)*reliable.to(points)
    groups = model.root_workspace_v34_groups
    return torch.stack([depth[...,groups==i].amax(-1) for i in range(3)], -1)

def loss(model, motion, data):
    regions = region_depth(model, motion, data)
    return model.root_workspace_v34_weight*reduce_channels(
        robust(regions/.03), data['frame_valid'])
