"""Coordinate conversions shared by dataset, statistics and rendering."""
import numpy as np
from scipy.spatial.transform import Rotation


def pose_to_object_relative(pose_axis, obj_pose):
    pose = np.asarray(pose_axis, dtype=np.float32).reshape(-1).copy()
    obj = np.asarray(obj_pose, dtype=np.float32).reshape(4, 4)
    root_rot = Rotation.from_rotvec(pose[:3]).as_matrix()
    rel_rot = obj[:3, :3].T @ root_rot
    pose[:3] = Rotation.from_matrix(rel_rot).as_rotvec().astype(np.float32)
    return pose


def pose_to_world(pose_axis, obj_pose):
    pose = np.asarray(pose_axis, dtype=np.float32).reshape(-1).copy()
    obj = np.asarray(obj_pose, dtype=np.float32).reshape(4, 4)
    root_rot = Rotation.from_rotvec(pose[:3]).as_matrix()
    world_rot = obj[:3, :3] @ root_rot
    pose[:3] = Rotation.from_matrix(world_rot).as_rotvec().astype(np.float32)
    return pose


def point_to_object_relative(point, obj_pose):
    obj = np.asarray(obj_pose, dtype=np.float32).reshape(4, 4)
    return obj[:3, :3].T @ (np.asarray(point, dtype=np.float32) - obj[:3, 3])


def point_to_world(point, obj_pose):
    obj = np.asarray(obj_pose, dtype=np.float32).reshape(4, 4)
    return obj[:3, :3] @ np.asarray(point, dtype=np.float32) + obj[:3, 3]


def translation_to_object_relative(trans, obj_pose, pelvis):
    """Convert SMPL-X ``transl`` with its canonical-pelvis convention.

    SMPL-X applies global orientation around the canonical pelvis, so ``transl``
    is not an ordinary point that can be transformed by ``R.T @ (t - o)``.
    """
    obj = np.asarray(obj_pose, dtype=np.float32).reshape(4, 4)
    trans = np.asarray(trans, dtype=np.float32).reshape(3)
    pelvis = np.asarray(pelvis, dtype=np.float32).reshape(3)
    R = obj[:3, :3]
    return R.T @ (trans - obj[:3, 3] + pelvis) - pelvis


def translation_to_world(trans_relative, obj_pose, pelvis):
    """Inverse of :func:`translation_to_object_relative`."""
    obj = np.asarray(obj_pose, dtype=np.float32).reshape(4, 4)
    trans_relative = np.asarray(trans_relative, dtype=np.float32).reshape(3)
    pelvis = np.asarray(pelvis, dtype=np.float32).reshape(3)
    return obj[:3, :3] @ (trans_relative + pelvis) - pelvis + obj[:3, 3]
