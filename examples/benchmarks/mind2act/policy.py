# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Translate the official Mind2Act observation and joint14 action contracts."""

import numpy as np

from scripts.evaluation.history import SampledHistory
from .scene_geometry import JOINTS, OPEN


FORMAT = "mind2act_eef20_joint12_v1"
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
PARTS = ("left_arm", "left_gripper", "right_arm", "right_gripper")


class Mind2ActPolicy:
    def __init__(self, client, geometry, identity, seed):
        client.interface.require("mind2act", {FORMAT: 32}, {FORMAT: 32}, 3)
        cfg = client.interface.config
        if (cfg["control_hz"], cfg["action_hz"], cfg["execute_steps"], cfg["history"]["stride"]) != (30, 30, 30, 30):
            raise ValueError("Mind2Act requires 30 controls per request and 1 Hz visual history")
        self.client, self.geometry, self.identity, self.seed = client, geometry, identity, seed
        self.reset()

    def get_metadata(self):
        return {**self.identity, "ready": True, "action_space": "joint14", "arm_units": "rad",
                "gripper_range": [0, 1], "control_hz": 30, "raw_state_dim": 14, "raw_action_dim": 14,
                "output_row_shift": 0, "cache_owner": "environment_client", "action_horizon": 30}

    def reset(self):
        self.history = SampledHistory(self.client.interface)
        self.tick = 0
        self.pending = None

    def update_obs(self, obs):
        if self.pending is not None or obs["frequency"] != 30:
            raise ValueError("Mind2Act requires one fresh 30 Hz observation per request")
        parts = [np.asarray(obs["state"][key], dtype=np.float32) for key in PARTS]
        if [p.shape for p in parts] != [(6,), (1,), (6,), (1,)]:
            raise ValueError("Expected left arm/gripper and right arm/gripper state")
        images = [np.asarray(obs["images"][key]) for key in CAMERAS]
        if any(im.dtype != np.uint8 or im.ndim != 3 or im.shape[0] != 3 for im in images):
            raise ValueError("Expected CHW RGB frames")
        images = [np.ascontiguousarray(im.transpose(1, 2, 0)) for im in images]
        self.pending = self.history.request(images, obs["task"], self.geometry.state(np.concatenate(parts)),
                                            self.tick, self.seed)

    def get_action(self):
        from time import perf_counter

        if self.pending is None:
            raise ValueError("Call update_obs before get_action")
        start = perf_counter()
        chunk, = self.client.predict([self.pending])
        chunk = chunk[self.client.interface.rows()]
        native = np.empty((len(chunk), 14), dtype=np.float32)
        native[:, JOINTS] = chunk[:, 20:]
        native[:, OPEN] = np.clip(chunk[:, [9, 19]], 0, 1)
        self.pending = None
        self.tick += len(chunk)
        return {"actions": native, "need_obs": True, "model_wall_s": perf_counter() - start}
