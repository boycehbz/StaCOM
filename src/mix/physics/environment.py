'''
 @FileName    : AMASSSampleEnv.py
 @EditTime    : 2021-12-20 15:00:02
 @Author      : Buzhen Huang
 @Email       : hbz@seu.edu.cn
 @Description : Create an environment for the current character, scene and mocap data.
                Input:
                @ target pose: A (51,) numpy for controllable joint represented with axis-angle (17*3)
                @ reference pose: A (57,) numpy for 3 base translation, 3 base rotation, 51 joint rotation
                @ current state: A (114,) numpy for 3 base translation, 3 base rotation, 51 joint rotation, 3 base linear velocity, 3 base angular velocity, 51 joint angular velocity
                Output:
                @ simulated state: A (114,) numpy

                All rotations are represented by axis-angle.
'''

from .env_base import EnvBase
from .amass_robot import HumanoidAMASS
from .amass_config import lwrist, rwrist
import numpy as np
import gym
import math
import os

from .data_utils import (
    AxisAnglePose2StateVector,
    AxisAngleState2StateVector,
    AxisAngleTarPose2QuaternionTarPose,
    StateVector2AxisAngle,
)

DEG2RAD = np.pi / 180
RAD2DEG = 180 / np.pi


class AMASSSampleEnv(EnvBase):
    simulation_step = 1 / 240.
    control_step    = 1 / 30.
    gravity         = 9.81
    lateralFriction = 5000000000
    KeyFrameDuration = 1 / 30.

    def __init__(
        self,
        render=False,
        data=None,
        person_ids=(0, 1),
        num_agents=None,
        object_mesh_path=None,
        object_poses=None,
        control_hz=30,
        object_mass=0.0,
        object_stability_seconds=0.2,
        object_stability_weight=1.0,
        object_penetration_weight=500.0,
        object_penetration_margin=0.02,
    ):
        # Keep the historical two-person default, but allow single-person
        # physics refinement.  The number of loaded Bullet robots must match
        # the contact target list and the CMA-ES state tensor.
        self.control_step = 1.0 / control_hz
        super().__init__(
            HumanoidAMASS, render, data,
            num_agents=len(person_ids) if num_agents is None else int(num_agents),
        )

        self.SMPL2Humanoid = [1, 4, 7, 2, 5, 8, 3, 6, 9, 12, 15, 13, 16, 18, 14, 17, 19]

        self.person_ids  = list(person_ids)[:self.num_agents]
        self.num_agents  = len(self.person_ids)
        self.object_mesh_path = object_mesh_path
        self.object_id    = None
        self.object_poses = object_poses
        self.max_frames   = -1
        self.start_index  = 0
        self.object_frame = self.start_index
        self.object_mass  = float(object_mass)
        self.object_stability_seconds = float(object_stability_seconds)
        self.object_stability_weight  = float(object_stability_weight)
        self.object_penetration_weight = float(object_penetration_weight)
        self.object_penetration_margin = float(object_penetration_margin)
        self.contact_targets = None

        for r in self.robots:
            r.pose_base_init()

        self._load_object()

        self.observation_space = self.robots[0].observation_space
        self.action_space      = self.robots[0].action_space
        self.temp_states = np.zeros((self.observation_space.shape[0]))
        self.times = int(self.control_step / self.simulation_step)

        if self.is_render:
            self._p.configureDebugVisualizer(self._p.COV_ENABLE_RENDERING, 1)


    def _quat_from_matrix(self, mat):
        trace = mat[0, 0] + mat[1, 1] + mat[2, 2]
        if trace > 0:
            s  = math.sqrt(trace + 1.0) * 2.0
            qw = 0.25 * s
            qx = (mat[2, 1] - mat[1, 2]) / s
            qy = (mat[0, 2] - mat[2, 0]) / s
            qz = (mat[1, 0] - mat[0, 1]) / s
        elif mat[0, 0] > mat[1, 1] and mat[0, 0] > mat[2, 2]:
            s  = math.sqrt(1.0 + mat[0, 0] - mat[1, 1] - mat[2, 2]) * 2.0
            qw = (mat[2, 1] - mat[1, 2]) / s
            qx = 0.25 * s
            qy = (mat[0, 1] + mat[1, 0]) / s
            qz = (mat[0, 2] + mat[2, 0]) / s
        elif mat[1, 1] > mat[2, 2]:
            s  = math.sqrt(1.0 + mat[1, 1] - mat[0, 0] - mat[2, 2]) * 2.0
            qw = (mat[0, 2] - mat[2, 0]) / s
            qx = (mat[0, 1] + mat[1, 0]) / s
            qy = 0.25 * s
            qz = (mat[1, 2] + mat[2, 1]) / s
        else:
            s  = math.sqrt(1.0 + mat[2, 2] - mat[0, 0] - mat[1, 1]) * 2.0
            qw = (mat[1, 0] - mat[0, 1]) / s
            qx = (mat[0, 2] + mat[2, 0]) / s
            qy = (mat[1, 2] + mat[2, 1]) / s
            qz = 0.25 * s
        return [qx, qy, qz, qw]

    def _load_object(self):
        if self.object_mesh_path is None or self.object_poses is None:
            return

        initial_index = min(self.start_index, len(self.object_poses) - 1)
        initial_pose  = self.object_poses[initial_index]
        initial_pos   = initial_pose[:3, 3].tolist()
        initial_quat  = self._quat_from_matrix(initial_pose[:3, :3])

        visual_shape = self._p.createVisualShape(
            shapeType=self._p.GEOM_MESH,
            fileName=self.object_mesh_path,
        )
        collision_shape = self._p.createCollisionShape(
            shapeType=self._p.GEOM_MESH,
            fileName=self.object_mesh_path,
        )
        self.object_id = self._p.createMultiBody(
            baseMass=self.object_mass,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=initial_pos,
            baseOrientation=initial_quat,
        )

    def _update_object_pose(self, frame_index):
        if self.object_id is None or self.object_poses is None:
            return
        frame_index = self._clamp_object_frame(frame_index)
        pose = self.object_poses[frame_index]
        pos  = pose[:3, 3].tolist()
        quat = self._quat_from_matrix(pose[:3, :3])
        self._p.resetBasePositionAndOrientation(self.object_id, pos, quat)

    def _object_target_pose(self, frame_index):
        if self.object_poses is None:
            return None, None
        frame_index = self._clamp_object_frame(frame_index)
        pose = self.object_poses[frame_index]
        pos  = pose[:3, 3]
        quat = self._quat_from_matrix(pose[:3, :3])
        return pos, quat

    def computeObjectStabilityCost(self, frame_index):
        if self.object_id is None or self.object_poses is None:
            return 0.0
        if self.object_stability_seconds <= 0 or self.object_stability_weight <= 0:
            return 0.0

        target_pos, target_quat = self._object_target_pose(frame_index)
        if target_pos is None:
            return 0.0

        state_id = self._p.saveState()
        try:
            steps = max(1, int(self.object_stability_seconds / self.simulation_step))
            for _ in range(steps):
                self._p.stepSimulation()

            cur_pos, cur_quat = self._p.getBasePositionAndOrientation(self.object_id)
            pos_err  = np.linalg.norm(np.asarray(cur_pos) - np.asarray(target_pos))
            diff_quat = self._p.getDifferenceQuaternion(cur_quat, target_quat)
            _, angle  = self._p.getAxisAngleFromQuaternion(diff_quat)
            rot_err   = abs(angle)
        finally:
            self._p.restoreState(state_id)
            self._p.removeState(state_id)

        return self.object_stability_weight * float(pos_err + rot_err)

    def _clamp_object_frame(self, frame_index):
        frame_index = int(frame_index)
        if self.object_poses is None:
            return frame_index
        max_index = len(self.object_poses) - 1
        if self.max_frames > 0:
            max_index = min(max_index, self.start_index + self.max_frames - 1)
        return max(self.start_index, min(frame_index, max_index))


    def reset(self):
        if self.is_render:
            self._p.configureDebugVisualizer(self._p.COV_ENABLE_RENDERING, 0)

        self.done = False
        self.object_frame = self.start_index
        self._update_object_pose(self.object_frame)

        states = []
        for r in self.robots:
            s = r.reset()
            states.append(s)
        states = np.stack(states, axis=0)

        if self.is_render and len(self.robots) > 0:
            self.camera.lookat(self.robots[0].body_xyz)
        if self.is_render:
            self._p.configureDebugVisualizer(self._p.COV_ENABLE_RENDERING, 1)

        return states

    def computeCost(self):
        wrist_contact_weight   = 80
        penetration_cost_weight = self.object_penetration_weight

        _robot_bak    = getattr(self, "robot",     None)
        _ref_state_bak = getattr(self, "ref_state", None)

        total_cost = 0.0
        wrist_contact_total = 0.0
        wrist_contact_costs = []
        wrist_contact_costs_per_wrist = []

        wrist_contact_per_agent = self.computeWristContactCost(wrist_contact_weight)
        penetration_costs       = self.computeHumanObjectPenetrationCost(penetration_cost_weight)
        penetration_cost_total  = 0.0

        for aid, robot in enumerate(self.robots):
            self.robot     = robot
            self.ref_state = self.ref_states[aid]

            wrist_costs = [float(v) for v in wrist_contact_per_agent[aid]]
            wrist_contact_costs_per_wrist.append(wrist_costs)
            wrist_contact_cost = sum(wrist_costs)
            wrist_contact_costs.append(wrist_contact_cost)
            wrist_contact_total += wrist_contact_cost

            penetration_cost = (
                float(penetration_costs[aid]) if aid < len(penetration_costs) else 0.0
            )
            penetration_cost_total += penetration_cost

            final_cost = wrist_contact_cost + penetration_cost
            total_cost += float(final_cost)

        self.robot     = _robot_bak
        self.ref_state = _ref_state_bak
        self.last_wrist_contact_cost               = wrist_contact_total
        self.last_wrist_contact_costs              = wrist_contact_costs
        self.last_wrist_contact_costs_per_wrist    = wrist_contact_costs_per_wrist
        self.last_object_penetration_cost          = penetration_cost_total

        return total_cost

    def computeWristContactCost(self, weight, search_dist=0.5):
        HAND_LENGTH = 0.10

        if self.object_id is None and self.contact_targets is None:
            return [[0.0, 0.0] for _ in self.robots]

        use_targets = (
            self.contact_targets is not None
            and len(self.contact_targets) == len(self.robots)
        )

        per_agent_wrist_costs      = []
        per_agent_wrist_min_dists  = []
        per_agent_wrist_has_points = []

        for agent_idx, robot in enumerate(self.robots):
            wrist_costs      = []
            wrist_min_dists  = []
            wrist_has_points = []

            for wrist_idx, wrist_link in enumerate([lwrist, rwrist]):
                left_target, right_target, left_valid, right_valid = \
                    self.contact_targets[agent_idx]
                target = right_target if wrist_idx == 1 else left_target
                valid  = right_valid  if wrist_idx == 1 else left_valid

                if not valid:
                    wrist_costs.append(0.0)
                    wrist_min_dists.append(0.0)
                    wrist_has_points.append(0.0)
                    continue

                link_state = self._p.getLinkState(robot.object_id[0], wrist_link)
                wrist_pos  = np.asarray(link_state[0], dtype=np.float64)
                dist_to_cp = float(np.linalg.norm(wrist_pos - np.asarray(target)))

                cost = weight * abs(dist_to_cp - HAND_LENGTH)
                wrist_costs.append(cost)
                wrist_min_dists.append(dist_to_cp)
                wrist_has_points.append(1.0)
            per_agent_wrist_costs.append(wrist_costs)
            per_agent_wrist_min_dists.append(wrist_min_dists)
            per_agent_wrist_has_points.append(wrist_has_points)

        self.last_wrist_contact_min_dists  = per_agent_wrist_min_dists
        self.last_wrist_contact_has_points = per_agent_wrist_has_points
        return per_agent_wrist_costs

    def computeHumanObjectPenetrationCost(self, weight=None, margin=None):
        if self.object_id is None:
            return [0.0 for _ in self.robots]

        if weight is None:
            weight = self.object_penetration_weight
        if margin is None:
            margin = self.object_penetration_margin

        per_agent_penetration_costs    = []
        per_agent_min_signed_dist      = []

        for robot in self.robots:
            link_ids = list(getattr(robot, '_linkIndicesAll', []))[1:]
            if len(link_ids) == 0:
                per_agent_penetration_costs.append(0.0)
                per_agent_min_signed_dist.append(float(margin))
                continue

            penetration_sum = 0.0
            min_signed_dist = float(margin)

            for link_idx in link_ids:
                pts = self._p.getClosestPoints(
                    robot.object_id[0],
                    self.object_id,
                    margin,
                    int(link_idx),
                    -1,
                )
                if len(pts) == 0:
                    continue
                link_min_dist   = min(float(p[8]) for p in pts)
                min_signed_dist = min(min_signed_dist, link_min_dist)
                if link_min_dist < 0.0:
                    penetration_sum += -link_min_dist

            per_agent_penetration_costs.append(float(weight) * float(penetration_sum))
            per_agent_min_signed_dist.append(float(min_signed_dist))

        self.last_object_penetration_costs          = per_agent_penetration_costs
        self.last_object_penetration_min_signed_dist = per_agent_min_signed_dist
        return per_agent_penetration_costs


    def step(self, pack):
        tar_poses, ref_states, cur_state, ext_forces, keyp_2d = pack

        num_agents = len(self.robots)
        tar_poses  = np.asarray(tar_poses)
        ref_states = np.asarray(ref_states)
        cur_state  = np.asarray(cur_state)

        W = tar_poses.shape[0]

        if ext_forces is None:
            ext_forces = np.zeros((W, num_agents, 3), dtype=np.float32)
        else:
            ext_forces = np.asarray(ext_forces)
            if ext_forces.ndim == 2 and ext_forces.shape[1] == 3:
                ext_forces = np.repeat(ext_forces[:, None, :], num_agents, axis=1)

        self.keyp_2d = keyp_2d

        sim_states_all_windows       = []
        total_reward                 = 0.0
        contact_costs                = []
        contact_costs_per_agent      = []
        contact_costs_per_wrist      = []
        contact_min_dists_per_wrist  = []
        contact_has_points_per_wrist = []
        stability_costs              = []
        penetration_costs            = []
        penetration_costs_per_agent  = []
        penetration_min_signed_dists = []

        cur_state_sv = []
        for aid in range(num_agents):
            cur_state_sv.append(AxisAngleState2StateVector(cur_state[aid]))

        for aid, robot in enumerate(self.robots):
            robot.initializePose(
                cur_state_sv[aid], robot.object_id[0],
                initBase=True, initializeVelocity=True,
            )

        for w in range(W):
            self._update_object_pose(self.object_frame + w)
            self.ref_states = []
            for aid in range(num_agents):
                ref_sv = AxisAngleState2StateVector(ref_states[w, aid])
                self.ref_states.append(ref_sv)

            tar_pose_w  = tar_poses[w]
            ext_force_w = ext_forces[w]

            tar_pose_quat = []
            for aid in range(num_agents):
                self.robots[aid].initializePose(
                    self.ref_states[aid], self.robots[aid]._kin_model,
                    initBase=True, initializeVelocity=True,
                )
                tar_pose_quat.append(AxisAngleTarPose2QuaternionTarPose(tar_pose_w[aid]))

            for _ in range(self.times):
                for aid in range(num_agents):
                    self.robots[aid].apply_action(tar_pose_quat[aid], ext_force_w[aid])
                self._p.stepSimulation()

            sim_states_this_window = []
            for aid in range(num_agents):
                s = self.robots[aid].getState()
                s = StateVector2AxisAngle(s)
                sim_states_this_window.append(s)
            sim_states_all_windows.append(sim_states_this_window)

            reward = self.computeCost()

            contact_costs.append(float(getattr(self, "last_wrist_contact_cost", 0.0)))
            contact_costs_per_agent.append(
                [float(v) for v in getattr(self, "last_wrist_contact_costs", [])]
            )
            contact_costs_per_wrist.append(
                [list(map(float, wrist)) for wrist in getattr(self, "last_wrist_contact_costs_per_wrist", [])]
            )
            contact_min_dists_per_wrist.append(
                [list(map(float, wrist)) for wrist in getattr(self, "last_wrist_contact_min_dists", [])]
            )
            contact_has_points_per_wrist.append(
                [list(map(float, wrist)) for wrist in getattr(self, "last_wrist_contact_has_points", [])]
            )
            penetration_costs.append(float(getattr(self, 'last_object_penetration_cost', 0.0)))
            penetration_costs_per_agent.append(
                [float(v) for v in getattr(self, 'last_object_penetration_costs', [])]
            )
            penetration_min_signed_dists.append(
                [float(v) for v in getattr(self, 'last_object_penetration_min_signed_dist', [])]
            )

            stability_cost = self.computeObjectStabilityCost(self.object_frame + w)
            stability_costs.append(float(stability_cost))
            reward += stability_cost
            total_reward += reward

        self.object_frame = self._clamp_object_frame(self.object_frame + W)

        sim_states_all_windows = np.asarray(sim_states_all_windows)
        info = {
            "contact_costs":                 contact_costs,
            "contact_costs_per_agent":       contact_costs_per_agent,
            "contact_costs_per_wrist":       contact_costs_per_wrist,
            "contact_min_dists_per_wrist":   contact_min_dists_per_wrist,
            "contact_has_points_per_wrist":  contact_has_points_per_wrist,
            "stability_costs":               stability_costs,
            "penetration_costs":             penetration_costs,
            "penetration_costs_per_agent":   penetration_costs_per_agent,
            "penetration_min_signed_dists":  penetration_min_signed_dists,
            "contact_cost_total":            float(np.sum(contact_costs)),
            "stability_cost_total":          float(np.sum(stability_costs)),
            "penetration_cost_total":        float(np.sum(penetration_costs)),
        }
        return sim_states_all_windows, total_reward, self.done, info
