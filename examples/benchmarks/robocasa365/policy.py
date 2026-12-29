# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert RoboCasa observations and predicted OSC actions."""

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.evaluation.robosuite import camera_to_world
from hwm.utils.robotics.geometry import encode_eef20, pose


VIDEO_KEY_ORDER = ("video.robot0_agentview_left", "video.robot0_eye_in_hand", "video.robot0_agentview_right")


def observation_poses(observation):
    base = pose(
        observation["state.base_position"], Rotation.from_quat(observation["state.base_rotation"]).as_matrix(),
    )
    eef = pose(
        observation["state.end_effector_position_relative"],
        Rotation.from_quat(observation["state.end_effector_rotation_relative"]).as_matrix(),
    )
    return base, eef


def native_action(row):
    delta = np.clip(row[:6], -1, 1)
    return {
        "action.end_effector_position": delta[:3],
        "action.end_effector_rotation": delta[3:],
        "action.gripper_close": np.array([1 if row[6] > 0 else -1], np.float32),
        "action.base_motion": np.r_[np.clip(row[7:10], -1, 1), 0].astype(np.float32),
        "action.control_mode": np.array([1 if row[10] > 0 else -1], np.float32),
    }


def predict_actions(client, history, obs, sim, tool, instruction, tick, seed):
    base, hand = observation_poses(obs)
    q = obs["state.gripper_qpos"]
    camera = camera_to_world(sim, "robot0_agentview_left")
    ee = encode_eef20(camera, base @ hand, tool, (q[0] - q[1]) / .08)[0]
    yaw = (np.arctan2(base[1, 0], base[0, 0]) + np.pi) % (2 * np.pi) - np.pi
    state = np.r_[ee, np.array([*base[:2, 3], yaw], dtype=np.float32)]
    request = history.request([obs[k] for k in VIDEO_KEY_ORDER], instruction, state, tick, seed)
    chunk, = client.predict([request])
    return chunk[client.interface.rows()]
