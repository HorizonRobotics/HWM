# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from scripts.evaluation.history import History


CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
JOINTS = ("left_arm_joint_state", "left_ee_joint_state", "right_arm_joint_state", "right_ee_joint_state")


def image(camera):
    data = camera["color"]
    if isinstance(data, bytes):
        shape = tuple(camera["shape"][:2]) + (3,)
        data = np.frombuffer(data, dtype=np.uint8).reshape(shape)
    return np.ascontiguousarray(data)


def native_action(row):
    return {JOINTS[0]: row[:6].tolist(), JOINTS[1]: [float(np.clip(row[6], 0, 1))],
            JOINTS[2]: row[7:13].tolist(), JOINTS[3]: [float(np.clip(row[13], 0, 1))]}


class Stream:
    def __init__(self, interface, seed):
        states = {"none": 0, "bimanual_qpos14": 14, "robotwin_eef20_joint12": 32}
        interface.require("robotwin", states, {"bimanual_qpos14": 14}, 3)
        self.kinematics = None
        if interface.config["state"]["format"] == "robotwin_eef20_joint12":
            from .kinematics import AlohaKinematics

            self.kinematics = AlohaKinematics()
        self.interface = interface
        self.seed = seed
        self.reset()

    def reset(self):
        self.history = History(self.interface)
        self.tick = -1
        self.obs = None

    def update(self, obs):
        cfg = self.interface.config
        frequency = obs.get("additional_info", {}).get("frequency")
        if frequency and frequency != cfg["control_hz"]:
            raise ValueError(f"Simulator clock {frequency} differs from model's {cfg['control_hz']} Hz")
        self.tick += 1
        self.views = [image(obs["vision"][key]) for key in CAMERAS]
        self.history.add(self.views[0])
        self.obs = obs

    def decode(self, chunk):
        # Live IK may return only a valid prefix of the trajectory.
        rows = self.interface.rows()
        return chunk[rows[rows < len(chunk)]]

    def request(self):
        obs = self.obs
        if obs is None:
            raise ValueError("No simulator observation available")
        if self.interface.config["state"]["format"] == "none":
            state = np.empty(0, dtype=np.float32)
        else:
            state = np.concatenate([np.asarray(obs["state"][key]).reshape(-1) for key in JOINTS])
            if self.kinematics is not None:
                state = self.kinematics(np.asarray(state, dtype=np.float32)[None])[0]
        return self.history.request(self.views, obs["instruction"], state, self.tick, self.seed)


class PolicyClient:
    _robotwin_protocol = "ws"

    def __init__(self, client, model_seed):
        self.client = client
        self.stream = Stream(client.interface, model_seed)
        self.model_seed = model_seed
        self.episodes = {}

    def close(self):
        self.env = None

    def call(self, func_name, obs=None):
        if func_name == "prepare_case":
            self.stream.seed = f"{self.model_seed}/{obs['task_name']}/{obs['seed']}"
        elif func_name == "reset":
            self.stream.reset()
        elif func_name == "update_obs":
            self.stream.update(obs)
        elif func_name == "get_action":
            chunk, = self.client.predict([self.stream.request()])
            return [native_action(row) for row in self.stream.decode(chunk)]
        elif func_name == "trial_end":
            # The SDK reuses this index if it rejects a trial before the first action.
            self.episodes[self.env.test_num] = (obs["seed"], obs["success"])
        else:
            raise NotImplementedError(func_name)
