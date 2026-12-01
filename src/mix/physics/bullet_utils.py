from __future__ import absolute_import
from __future__ import division

import functools
import inspect
import os
import time

current_dir = os.path.dirname(os.path.realpath(__file__))

import numpy as np
import pybullet
import pybullet_data
import math

class BulletClient(object):
    """A wrapper for pybullet to manage different clients."""

    def __init__(self, connection_mode=None):
        """Creates a Bullet client and connects to a simulation.

    Args:
      connection_mode:
        `None` connects to an existing simulation or, if fails, creates a
          new headless simulation,
        `pybullet.GUI` creates a new simulation with a GUI,
        `pybullet.DIRECT` creates a headless simulation,
        `pybullet.SHARED_MEMORY` connects to an existing simulation.
    """
        self._shapes = {}

        if connection_mode is None:
            self._client = pybullet.connect(pybullet.SHARED_MEMORY)
            if self._client >= 0:
                return
            else:
                connection_mode = pybullet.DIRECT
        self._client = pybullet.connect(connection_mode,
                                        options='--background_color_red=1.0 --background_color_green=1.0 --background_color_blue=1.0 --width=960 --height=540')

    def __del__(self):
        """Clean up connection if not already done."""
        try:
            self.disconnect()
        except pybullet.error:
            pass

    def disconnect(self):
        if self._client >= 0:
            pybullet.disconnect(physicsClientId=self._client)
            self._client = -1

    def __getattr__(self, name):
        """Inject the client id into Bullet functions."""
        attribute = getattr(pybullet, name)
        if inspect.isbuiltin(attribute):
            if name not in [
                "invertTransform",
                "multiplyTransforms",
                "getMatrixFromQuaternion",
                "getEulerFromQuaternion",
                "computeViewMatrixFromYawPitchRoll",
                "computeProjectionMatrixFOV",
                "getQuaternionFromEuler",
            ]:  # A temporary hack for now.
                attribute = functools.partial(attribute, physicsClientId=self._client)
        return attribute


            # time.sleep(1./30)


class Camera:
    def __init__(self, bc, fps=60, dist=2.5, yaw=0, pitch=0):
        self._p = bc
        self._cam_dist = dist
        self._cam_yaw = yaw
        self._cam_pitch = pitch
        self._coef = np.array([1.0, 1.0, 0.1])

        self._fps = fps
        self._target_period = 1 / (fps * 1.02)
        self._counter = time.perf_counter()

    def track(self, pos, smooth_coef=None):
        self.wait()

        smooth_coef = self._coef if smooth_coef is None else smooth_coef
        assert (smooth_coef <= 1).all(), "Invalid camera smoothing parameters"

        yaw, pitch, dist, lookat_ = self._p.getDebugVisualizerCamera()[-4:]
        lookat = (1 - smooth_coef) * lookat_ + smooth_coef * pos

        self.camera_target = lookat
        self._p.resetDebugVisualizerCamera(dist, yaw, pitch, lookat)

        # Remember camera for reset
        self._cam_yaw, self._cam_pitch, self._cam_dist = yaw, pitch, dist

    def lookat(self, pos):
        self.camera_target = pos
        self._p.resetDebugVisualizerCamera(
            self._cam_dist, self._cam_yaw, self._cam_pitch, pos
        )

    def dump_rgb_array(self):
        width, height, view_mat, proj_mat = self._p.getDebugVisualizerCamera()[0:4]
        width = 1920
        height = 1080

        distance = 200
        # distance = 3
        target = np.array(self.camera_target)
        target[-1] += 0.5
        target[0] -= 4
        yaw = self._cam_yaw
        pitch = self._cam_pitch
        # view_mat = self._p.computeViewMatrixFromYawPitchRoll(target, distance, self._cam_yaw, self._cam_pitch, 0, upAxisIndex=2)
        view_mat = self._p.computeViewMatrixFromYawPitchRoll(target, distance, yaw, pitch, 0, upAxisIndex=2)

        fov = 3.0
        aspect = width / height
        nearVal = 0.01
        farVal = 1000

        proj_mat = self._p.computeProjectionMatrixFOV(fov, aspect, nearVal, farVal)
        # make the light source follow the character
        # self._p.configureDebugVisualizer(lightPosition=np.array([5, 5, 100]))

        (_, _, rgb_array, _, _) = self._p.getCameraImage(
            width=int(width),
            height=int(height),
            viewMatrix=view_mat,
            projectionMatrix=proj_mat,
            renderer=pybullet.ER_BULLET_HARDWARE_OPENGL,
            flags=pybullet.ER_NO_SEGMENTATION_MASK,
            lightDirection=target,
        )

        # rgb_array = rgb_array[:, :, :3]

        return rgb_array

    def wait(self):
        delta = time.perf_counter() - self._counter
        time.sleep(max(self._target_period - delta, 0))
        now = time.perf_counter()
        self._fps = 0.99 * self._fps + 0.01 / (now - self._counter)
        self._counter = now
        self._p.configureDebugVisualizer(self._p.COV_ENABLE_SINGLE_STEP_RENDERING, 1)
