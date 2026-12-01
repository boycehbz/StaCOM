import torch

def ground_plane(data, default_height=0.0):
    """Return (nx, ny, nz, d), where n.local_vertex + d is floor clearance.

    Vertices already contain the SMPL-X pelvis offset: do NOT apply the
    translation-parameter pelvis correction to vertices a second time.
    Optional ground_height is a world-Y scalar, (B,), or (B,T) tensor.
    """
    obj = data.get("motion_frame", data["obj_pose"])
    height = torch.as_tensor(data.get("ground_height", default_height), device=obj.device, dtype=obj.dtype)
    if height.ndim == 1:
        height = height[:, None]
    height = torch.broadcast_to(height, obj.shape[:2])
    return torch.cat((obj[..., 1, :3], (obj[..., 1, 3] - height).unsqueeze(-1)), -1)

def vertex_heights(vertices, plane):
    return (vertices * plane[..., None, :3]).sum(-1) + plane[..., None, 3]

def foot_heights(heights, left_indices, right_indices):
    return torch.stack((heights[..., left_indices].amin(-1),
                        heights[..., right_indices].amin(-1)), -1)

def masked_mean(value, mask):
    return (value * mask).sum() / mask.sum().clamp_min(1.0)
