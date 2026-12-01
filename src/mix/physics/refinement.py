"""Apply the StaCOM Bullet contact and stability objective before the last flow step."""
from contextlib import closing

import numpy as np
import torch

from mix.physics.environment import AMASSSampleEnv
from mix.physics.optimizer import CMA
from utils.foot_geometry import raw_rotations
from utils.rotation_conversions import axis_angle_to_matrix, matrix_to_axis_angle, matrix_to_rotation_6d


# The URDF uses a 57-D target: translation, root orientation and these 17 joints.
BODY_JOINTS = (1, 4, 7, 2, 5, 8, 3, 6, 9, 12, 15, 13, 16, 18, 14, 17, 19)
ARM_JOINTS = BODY_JOINTS[-6:]
GENERATIONS = 20
POPULATION = 12


def optimize_frame(env, snapshot, states, points, valid, frame, hz):
    ref = states[frame]
    prev = states[max(0, frame - 1)]
    current = np.concatenate((prev, (ref - prev) * hz), axis=-1)
    reference = np.concatenate((ref, np.zeros_like(ref)), axis=-1)[None]
    env.contact_targets = [(*targets, *flags) for targets, flags in zip(points[frame], valid[frame])]
    active = valid[frame].any(axis=-1)
    size = int(active.sum()) * 18
    zero = np.zeros(size)
    forces = np.zeros((1, 2, 3))

    def score(delta):
        env._p.restoreState(snapshot)
        env.object_frame = int(frame)
        target = ref.copy()
        target[active, -18:] += delta.reshape(-1, 18)
        _, cost, _, _ = env.step((target[None], reference, current, forces, None))
        if not np.isfinite(cost):
            raise ValueError(f'Nonfinite Bullet stability cost at frame {frame}')
        return cost

    best = zero
    initial_cost = best_cost = score(zero)
    # Only the clavicles, shoulders and elbows vary. The generated stance,
    # root, finger poses and the prescribed object trajectory stay fixed.
    bounds = np.tile([-0.15, 0.15], (size, 1))
    optimizer = CMA(zero, sigma=0.05, bounds=bounds, seed=42 + int(frame), population_size=POPULATION)
    for _ in range(GENERATIONS):
        population = []
        for _ in range(POPULATION):
            delta = optimizer.ask()
            cost = score(delta)
            population.append((delta, cost))
            if cost < best_cost:
                best, best_cost = delta.copy(), cost
        optimizer.tell(population)
    correction = np.zeros((2, 6, 3), dtype=np.float32)
    correction[active] = best.reshape(-1, 6, 3)
    return correction, initial_cost - best_cost


@torch.no_grad()
def refine(x, *, model, data, trajectory, contacts, mesh_path, floor):
    valid = contacts['valid'] > .5
    active_frames = np.flatnonzero(valid.any(axis=(1, 2)))
    frames = active_frames[::3]
    report = dict(frames_solved=0, candidates_evaluated=0, improved_frames=0, applied_actor_frames=0)
    if not len(frames):
        return x, report

    motion = x * model.global_std + model.global_mean
    poses = matrix_to_axis_angle(raw_rotations(motion)).transpose(0, 1)
    pose = poses.cpu().numpy()
    trans = (motion[..., 322:325] + data['motion_frame'][..., :3, 3]).transpose(0, 1).cpu().numpy()
    trans[..., 1] -= floor
    obj = trajectory.copy()
    obj[:, 1, 3] -= floor
    points = contacts['points_unmasked'].copy()
    points[..., 1] -= floor
    states = np.concatenate((trans, pose[:, :, 0], pose[:, :, BODY_JOINTS].reshape(len(pose), 2, 51)), axis=-1)
    deltas = np.zeros((len(pose), 2, 6, 3), dtype=np.float32)
    hz = model.motion_fps
    print(f'CMA-ES: {len(frames)} contact frames, {GENERATIONS} generations per frame', flush=True)
    with closing(AMASSSampleEnv(data='', object_mesh_path=str(mesh_path), object_poses=obj,
                                control_hz=hz, object_mass=5., object_stability_seconds=.05,
                                object_stability_weight=10.)) as env:
        env.reset()
        snapshot = env._p.saveState()
        try:
            for frame in frames:
                deltas[frame], gain = optimize_frame(env, snapshot, states, points, valid, frame, hz)
                report['frames_solved'] += 1
                report['candidates_evaluated'] += GENERATIONS * POPULATION
                report['improved_frames'] += int(gain > 0.)
        finally:
            env._p.removeState(snapshot)

    # Interpolate corrections only inside uninterrupted contact intervals.
    for first, last in zip(frames, frames[1:]):
        if last - first == 3:
            for offset in (1, 2):
                blend = offset / 3
                deltas[first + offset] = (1-blend)*deltas[first] + blend*deltas[last]
    deltas *= valid.any(axis=-1)[:, :, None, None]
    changed = np.any(deltas != 0, axis=(2, 3))
    if not changed.any():
        return x, report
    # Map the accepted targets back into the generated representation. Preserve
    # every untouched frame exactly and rebuild the auxiliary joints for edited poses.
    frame_ids, actor_ids = np.nonzero(changed)
    frames_gpu = torch.as_tensor(frame_ids, device=x.device)
    actors_gpu = torch.as_tensor(actor_ids, device=x.device)
    selected = motion[actors_gpu, frames_gpu].clone()
    arm_pose = poses[frames_gpu, actors_gpu][:, ARM_JOINTS] + torch.as_tensor(deltas[changed], device=x.device)
    arm_six = matrix_to_rotation_6d(axis_angle_to_matrix(arm_pose))
    indices = [6*joint + component for joint in ARM_JOINTS for component in range(6)]
    selected[:, indices] = arm_six.flatten(1)
    pose_vectors = matrix_to_axis_angle(raw_rotations(selected[:, None])).reshape(len(selected), 156)
    body = model.smpl.output(selected[:, 312:322], pose_vectors, selected[:, 322:325])
    original_palms = model.smpl(selected[:, 312:322], poses[frames_gpu, actors_gpu].flatten(1),
                                selected[:, 322:325], joints_only=True)[:, [28, 43]]
    origin = data['motion_frame'][actors_gpu, frames_gpu, :3, 3]
    targets = torch.as_tensor(contacts['points_unmasked'][frame_ids, actor_ids], device=x.device) - origin[:, None]
    mask = torch.as_tensor(valid[frame_ids, actor_ids], device=x.device)
    before = (original_palms - targets).norm(dim=-1)
    after = (body.joints[:, [28, 43]] - targets).norm(dim=-1)
    keep = ((after <= before + .01) | ~mask).all(dim=1)
    report['applied_actor_frames'] = int(keep.sum())
    updated = x.clone()
    if keep.any():
        selected[:, 325:] = model.smpl.auxiliary_joints(body).flatten(1)
        normalized = (selected - model.global_mean.reshape(-1)) / model.global_std.reshape(-1)
        channels = indices + list(range(325, x.shape[-1]))
        updated[actors_gpu[keep, None], frames_gpu[keep, None], channels] = normalized[keep][:, channels]
    return updated, report
