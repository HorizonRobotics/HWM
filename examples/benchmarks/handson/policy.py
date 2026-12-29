# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.evaluation.history import SampledHistory
from .aperture import HAND_CHANNELS, ROOT, SIDES, load_hands


FORMAT = "handson_eef20_wuji40_v1"
CAMERAS = ("base", "wrist_left", "wrist_right")


class HandsOnPolicy:
    def __init__(self, client, model_seed):
        client.interface.require("handson", {FORMAT: 60}, {FORMAT: 60}, 3)
        config = client.interface.config
        if (config["control_hz"], config["action_hz"], config["execute_steps"], config["history"]["stride"]) != (30, 30, 30, 30):
            raise ValueError("HandsOn requires 30 controls per request and 1 Hz visual history")
        self.client, self.seed = client, model_seed
        self.camera = np.asarray(json.loads((ROOT / "camera.json").read_text())["T_camera_from_world"])
        self.aperture, self.palms = load_hands()
        self.endpoints = config["opening_endpoints"]
        self.history = SampledHistory(client.interface)
        self.tick = 0

    def predict(self, obs):
        state = np.asarray(obs["state"], dtype=np.float32)
        images = [np.asarray(obs[key]) for key in CAMERAS]
        if (set(obs) != {"state", "prompt", *CAMERAS} or state.shape != (52,) or not np.isfinite(state).all()
                or any(im.dtype != np.uint8 or im.ndim != 3 or im.shape[2] != 3 for im in images)):
            raise ValueError("Expected HandsOn RGB, measured EEF52 and instruction")
        observed = np.empty(60, dtype=np.float32)
        for i, side in enumerate(SIDES):
            native, eef, fingers = HAND_CHANNELS[i]
            row = state[native]
            joints = row[6:]
            rotation = Rotation.from_rotvec(row[3:6]).as_matrix()
            aperture = self.aperture.distance(joints, side)
            observed[eef] = self.palms[i].encode(
                joints[None], row[None, :3], rotation[None], self.camera, self.endpoints[i], aperture,
            )[0]
            observed[fingers] = joints
        request = self.history.request(images, obs["prompt"], observed, self.tick, self.seed)
        chunk, = self.client.predict([request])
        chunk = chunk[self.client.interface.rows()]
        actions = np.empty((len(chunk), 52), dtype=np.float32)
        for palm, (native, eef, fingers) in zip(self.palms, HAND_CHANNELS, strict=True):
            actions[:, native] = palm.decode(chunk[:, eef], chunk[:, fingers], self.camera)
        self.tick += len(chunk)
        return actions
