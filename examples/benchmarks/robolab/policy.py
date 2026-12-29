# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
from scipy.spatial.transform import Rotation

from hwm.utils.robotics.geometry import encode_eef20, pose
from scripts.evaluation.history import History


VIEWS = ("over_shoulder_left_camera", "wrist_cam", "over_shoulder_right_camera")
# A one-radian jump in one 15 Hz control step is well beyond the arm's speed limits.
MAX_JOINT_STEP = 1.0


def validate(interface):
    interface.require("robolab", {"robolab_eef20_joint7": 27}, {"robolab_joint7_delta_openness": 8}, 3)
    cfg = interface.config
    if (cfg["action_hz"], cfg["control_hz"], cfg["chunk_size"], cfg["execute_steps"]) != (30, 15, 48, 24):
        raise ValueError("Expected 48 predictions at 30 Hz and 24 controls at 15 Hz")
    tool = np.asarray(cfg["flange_to_model"], dtype=float)
    if tool.shape != (4, 4) or not np.isfinite(tool).all():
        raise ValueError("Invalid RoboLab flange calibration")
    return tool


def row(tensor):
    return tensor[0].detach().cpu().numpy()


def transform(position, wxyz):
    if not np.isfinite(position).all() or not np.isclose(np.linalg.norm(wxyz), 1, atol=1e-2):
        raise ValueError(f"Invalid pose: position={position}, quaternion={wxyz}")
    return pose(position, Rotation.from_quat(np.roll(wxyz, -1)).as_matrix())


class PolicyClient:
    """One official RoboLab environment per simulation process."""

    def __init__(self, env, client, seed, trace=None, status=None):
        self.client, self.seed, self.trace = client, seed, trace
        self.status = status
        self.tool = validate(client.interface)
        if env.num_envs != 1 or not np.isclose(env.step_dt, 1 / 15):
            raise ValueError("RoboLab requires one environment at 15 Hz")
        self.robot = env.scene["robot"].data
        self.camera = env.scene[VIEWS[0]]
        self.camera.cfg.update_latest_camera_pose = True

    def begin_episode(self, episode):
        self.episode = episode
        self.reset()

    def reset(self):
        self.tick = 0
        self.previous_joints = self.last_action = None
        self.history = History(self.client.interface)
        self.pending = iter(())

    def replan(self, obs, instruction, main, joints, flange):
        proprio = obs["proprio_obs"]
        camera = self.camera.data
        root = transform(row(self.robot.root_pos_w), row(self.robot.root_quat_w))
        optical = transform(row(camera.pos_w), row(camera.quat_w_ros))
        eef = encode_eef20(np.linalg.solve(root, optical), flange, self.tool, 1 - row(proprio["gripper_pos"]).item())
        views = [main, *(row(obs["image_obs"][name]) for name in VIEWS[1:])]
        request = self.history.request(views, instruction, np.r_[eef[0], joints], self.tick,
                                       f"{self.seed}/{self.episode}")
        chunk, = self.client.predict([request])
        # All seven deltas refer to the measured joints at the start of this chunk.
        commands = chunk[self.client.interface.rows()]
        commands[:, :7] += joints
        commands[:, 7] = 1 - commands[:, 7].clip(0, 1)
        if self.trace:
            print(json.dumps(dict(episode=self.episode, step=self.tick, state=request["state"].tolist(),
                                  offsets=request["memory_frame_offsets"], chunk=chunk.tolist())), file=self.trace)
        return iter(commands)

    def infer_batch(self, obs, instruction, *, env_ids):
        if list(env_ids) != [0]:
            raise ValueError(f"Unexpected RoboLab environment IDs: {env_ids}")
        proprio = obs["proprio_obs"]
        joints = row(proprio["arm_joint_pos"]).reshape(7)
        try:
            if not np.isfinite(joints).all() or not np.isfinite(row(proprio["gripper_pos"])).all():
                raise ValueError("Non-finite joint or gripper position")
            if self.previous_joints is not None and np.max(np.abs(joints - self.previous_joints)) > MAX_JOINT_STEP:
                raise ValueError(f"Arm joint jump from {self.previous_joints}")
            flange = transform(row(proprio["ee_pos"]), row(proprio["ee_quat"]))
        except ValueError as error:
            raise ValueError(f"{error} at episode={self.episode} step={self.tick} "
                             f"joints={joints} last_action={self.last_action}") from error
        self.previous_joints = joints.copy()
        main = row(obs["image_obs"][VIEWS[0]])
        self.history.add(main)
        action = next(self.pending, None)
        if action is None:
            if self.status:
                self.status.write_text(f"episode={self.episode} step={self.tick}")
            self.pending = self.replan(obs, instruction, main, joints, flange)
            action = next(self.pending)
        self.last_action = action
        if self.trace:
            print(json.dumps(dict(episode=self.episode, step=self.tick, action=action.tolist())), file=self.trace)
        self.tick += 1
        return {0: {"action": action}}
