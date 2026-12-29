# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from hwm.utils.robotics.geometry import encode_eef20, pose, rotation6d
from scripts.evaluation.history import History
from scripts.evaluation.robosuite import PandaToolFrames, camera_to_world


EEF20 = {"libero_eef20": 20}


def world_targets(actions, camera, tool, cfg):
    query = np.arange(cfg["execute_steps"]) * cfg["action_hz"] / cfg["control_hz"]
    if query[-1] > len(actions) - 1:
        raise ValueError("Pose interpolation exceeds the predicted action trajectory")
    active = np.asarray(actions[:int(np.ceil(query[-1])) + 1, 10:], dtype=np.float64)
    source = np.arange(len(active))
    rotations = rotation6d(active[:, 3:9])
    targets = np.repeat(np.eye(4)[None], len(query), axis=0)
    targets[:, :3, 3] = np.stack([np.interp(query, source, axis) for axis in active[:, :3].T], axis=-1)
    targets[:, :3, :3] = Slerp(source, Rotation.from_matrix(rotations))(query).as_matrix() if len(active) > 1 else rotations
    return camera @ targets @ np.linalg.inv(tool), active[np.floor(query + 1e-10).astype(int), -1]


def images(obs, cfg):
    col = -1 if cfg.get("rgb_orientation", "rotate180") == "rotate180" else 1
    return [np.ascontiguousarray(obs[key][::-1, ::col]) for key in ("agentview_image", "robot0_eye_in_hand_image")]


def observation(obs, camera, frames):
    quat = Rotation.from_quat(obs["robot0_eef_quat"])
    pos = obs["robot0_eef_pos"]
    fingers = obs["robot0_gripper_qpos"]
    openness = (fingers[0] - fingers[1]) / .08
    native = pose(pos, quat.as_matrix() @ frames.body_to_site)
    return encode_eef20(camera, native, frames.site_to_tool, openness)[0]


def osc_target(env, target, openness):
    controller = env.robots[0].controller
    controller.update(force=True)
    delta = (target[:3, 3] - controller.ee_pos) / .05
    rot = Rotation.from_matrix(target[:3, :3] @ controller.ee_ori_mat.T).as_rotvec() / .5
    return np.r_[np.clip(np.r_[delta, rot], -1, 1), -1 if openness > .5 else 1]


class PolicyLoop:
    """Common observation, history and action coordinates for benchmark and live control."""

    def __init__(self, env, interface):
        self.env = env
        self.cfg = interface.config
        if env.env.control_freq != self.cfg["control_hz"]:
            raise ValueError("LIBERO and model clocks differ")
        self.frames = PandaToolFrames.from_sim(env.sim, env.robots[0])
        self.history = History(interface)
        self.tick = None
        self.camera = None

    def capture(self, obs, tick):
        views = images(obs, self.cfg)
        if tick != self.tick:
            self.history.add(views[0])
            self.tick = tick
        return views

    def request(self, obs, views, instruction, seed=None):
        self.camera = camera_to_world(self.env.sim, "agentview")
        state = observation(obs, self.camera, self.frames)
        return self.history.request(views, instruction, state, self.tick, seed)

    def decode(self, chunk):
        poses, grips = world_targets(chunk, self.camera, self.frames.site_to_tool, self.cfg)
        return zip(poses, grips, strict=True)

    def control(self, target):
        return osc_target(self.env, *target)
