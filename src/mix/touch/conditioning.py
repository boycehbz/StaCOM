import numpy as np

import trimesh

def build_fixed_condition(mesh, obj_traj, seed=42):
    """构建固定模型输入：6D obj_points（无 affordance）+ BPS + obj_pose。

    和 imutils.build_contact_condition 的区别：
    - obj_points 是 6D（xyz + normal），不含 affordance
    - 不需要 affordance_scores 输入
    """
    num_frames = obj_traj.shape[0]
    num_points = 1024

    # 显式传入 trimesh seed；与新 valid 训练分支的几何输入一致。
    np.random.seed(42)
    sample_kwargs = {} if seed is None else {'seed': seed}
    sampled_points, face_indices = trimesh.sample.sample_surface(mesh, num_points, **sample_kwargs)
    sampled_points = sampled_points.astype(np.float32)
    face_normals = mesh.face_normals[face_indices].astype(np.float32)

    # BPS：1024 维形状指纹（和训练一致）
    rng = np.random.default_rng(42)
    directions = rng.normal(size=(1024, 3))
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-8)
    radii = rng.random(1024) ** (1.0 / 3.0)
    bps_basis = (directions * radii[:, None]).astype(np.float32)
    dense_points = trimesh.sample.sample_surface(mesh, 4096, **sample_kwargs)[0].astype(np.float32)
    centered = dense_points - dense_points.mean(axis=0, keepdims=True)
    max_norm = np.linalg.norm(centered, axis=1).max()
    normalized = centered / (max_norm if max_norm >= 1e-6 else 1.0)
    bps_vector = np.linalg.norm(
        bps_basis[:, None, :] - normalized[None, :, :], axis=-1
    ).min(axis=1).astype(np.float32)

    # 每帧世界坐标点 + 世界法向（6D，无 affordance）
    obj_points = np.zeros((num_frames, num_points, 6), dtype=np.float32)
    points_h = np.ones((num_points, 4), dtype=np.float32)
    points_h[:, :3] = sampled_points
    for frame in range(num_frames):
        world_points = (obj_traj[frame] @ points_h.T).T[:, :3]
        world_normals = (obj_traj[frame, :3, :3] @ face_normals.T).T
        nrm = np.linalg.norm(world_normals, axis=1, keepdims=True)
        world_normals = np.where(nrm > 1e-8, world_normals / nrm, 0.0)
        obj_points[frame] = np.concatenate([world_points, world_normals], axis=1)

    obj_bps = np.repeat(bps_vector[None, :], num_frames, axis=0)
    return {"obj_pose": obj_traj, "obj_points": obj_points, "obj_bps": obj_bps}
