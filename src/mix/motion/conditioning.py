from pathlib import Path

import numpy as np

import torch

from scipy.spatial import cKDTree

from mix.motion.pair_dataset import collate_pairs

from utils.storage import validate_trajectory

from mix.touch.conditioning import build_fixed_condition

def inputs(mesh, trajectory, contacts, geometry, mesh_path, ground_height=0.):
    trajectory = validate_trajectory(trajectory)
    condition = build_fixed_condition(mesh, trajectory, seed=42)
    t = len(trajectory)
    origin = trajectory[0, :3, 3].copy()
    origin[1] = 0
    frame = np.broadcast_to(np.eye(4, dtype=np.float32), (t, 4, 4)).copy()
    frame[:, :3, 3] = origin
    world = contacts['points_unmasked']
    local = np.einsum('tji,tphj->tphi', trajectory[:, :3, :3], world-trajectory[:, None, None, :3, 3])
    nearest = cKDTree(mesh.vertices).query(local.reshape(-1, 3))[1]
    normal = np.asarray(mesh.vertex_normals)[nearest].reshape(local.shape).astype(np.float32)
    normal = np.einsum('tij,tphj->tphi', trajectory[:, :3, :3], normal)
    pair = []
    for person in range(2):
        valid = contacts['valid'][:, person, None]
        sample = {k: torch.from_numpy(condition[k]) for k in ('obj_pose', 'obj_bps', 'obj_points')}
        sample.update(motion_frame=torch.from_numpy(frame), ground_height=torch.tensor(float(ground_height)), frame_valid=torch.ones(t),
            contact_points=torch.from_numpy((world[:, person, None]-origin)*valid[..., None]),
            contact_valid=torch.from_numpy(valid), contact_normals=torch.from_numpy(normal[:, person, None]*valid[..., None]),
            object_mesh_path=str(Path(mesh_path).resolve()), **geometry)
        pair.append(sample)
    return collate_pairs([pair])
