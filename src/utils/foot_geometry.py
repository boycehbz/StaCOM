"""Local foot articulation constraints shared by training, FK and export.

Bounds are empirical modelling limits in SMPL-X local coordinates, not a
medical range-of-motion claim. Root, hip, knee and step timing are untouched.
"""
import math
import torch
import torch.nn.functional as F
from utils.rotation_conversions import (
    rotation_6d_to_matrix, matrix_to_axis_angle, axis_angle_to_matrix,
    matrix_to_rotation_6d,
)

JOINTS = (7, 8, 10, 11)


def principal_log(rotation):
    value = matrix_to_axis_angle(rotation)
    angle = value.norm(dim=-1, keepdim=True)
    return torch.where(angle > math.pi,
                       value * (1 - 2 * math.pi / angle.clamp_min(1e-8)), value)


def raw_rotations(motion):
    # The repository converter flattens leading dimensions internally.
    return rotation_6d_to_matrix(motion[..., :312].reshape(-1, 6)).reshape(*motion.shape[:2],52,3,3)


def coordinates(rotation, center, radius):
    return (principal_log(rotation[..., list(JOINTS), :, :])-center)/radius


def constrain_rotations(rotation, center, radius):
    local = principal_log(rotation[..., list(JOINTS), :, :])
    delta = local-center
    distance = (delta/radius).norm(dim=-1, keepdim=True)
    bounded = center+delta/distance.clamp_min(1.)
    result = rotation.clone()
    # Exact identity inside the allowed set, including the backward path.
    result[..., list(JOINTS), :, :] = torch.where(
        (distance > 1)[..., None], axis_angle_to_matrix(bounded),
        rotation[..., list(JOINTS), :, :])
    return result


def project(motion, center, radius):
    rotation = raw_rotations(motion)
    bounded = constrain_rotations(rotation, center, radius)
    outside = coordinates(rotation, center, radius).norm(dim=-1) > 1
    six = motion[..., :312].reshape(*motion.shape[:2], 52, 6).clone()
    six[..., list(JOINTS), :] = torch.where(outside[..., None],
        matrix_to_rotation_6d(bounded[..., list(JOINTS), :, :]),
        six[..., list(JOINTS), :])
    return torch.cat((six.flatten(-2), motion[..., 312:]), -1)


def average(value, valid):
    valid = torch.broadcast_to(valid, value.shape)
    return (value*valid).sum()/valid.sum().clamp_min(1)


def losses(raw, reference, valid, center, radius, weights):
    actor = raw_rotations(raw)
    teacher = raw_rotations(reference.detach())
    distance = coordinates(actor, center, radius).norm(dim=-1)
    teacher_ok = coordinates(teacher, center, radius).norm(dim=-1) <= 1.00001
    mask = valid[..., None]*teacher_ok
    a, g = actor[..., list(JOINTS), :, :], teacher[..., list(JOINTS), :, :]
    # Supervise the RAW output: projection cannot conceal an invalid prediction.
    chord = (a-g).square().sum((-1, -2)) / (8*math.sin(math.radians(10)/2)**2)
    limit = average(F.relu(distance-1).square(), valid[..., None])
    pose = average(chord, mask)
    velocity = raw.sum()*0
    if raw.shape[1] > 1:
        da = a[:, :-1].transpose(-1, -2) @ a[:, 1:]
        dg = g[:, :-1].transpose(-1, -2) @ g[:, 1:]
        # Do not teach a template splice or an extreme fitted jump.
        coherent = principal_log(dg).norm(dim=-1) < math.radians(15)
        pair = mask[:, 1:]*mask[:, :-1]*coherent
        error = (da-dg).square().sum((-1, -2))/(8*math.sin(math.radians(5)/2)**2)
        velocity = average(error, pair)
    return dict(foot_local_pose_loss=weights['pose']*pose,
                foot_local_limit_loss=weights['limit']*limit,
                foot_local_velocity_loss=weights['velocity']*velocity)


@torch.no_grad()
def metrics(raw, valid, center, radius):
    rotation = raw_rotations(raw)
    coord = coordinates(rotation, center, radius).norm(dim=-1)
    bounded = constrain_rotations(rotation, center, radius)
    delta = principal_log(bounded[..., list(JOINTS), :, :] @
                          rotation[..., list(JOINTS), :, :].transpose(-1, -2)).norm(dim=-1)
    selected = valid > .5
    return dict(outside_rate=float((coord[selected] > 1.00001).float().mean()),
                max_radius=float(coord[selected].max()),
                projection_mean_deg=float(delta[selected].mean()*180/math.pi),
                local_angle_mean_deg=(principal_log(rotation[..., list(JOINTS), :, :]).norm(dim=-1)[selected].mean(0)*180/math.pi).tolist())
