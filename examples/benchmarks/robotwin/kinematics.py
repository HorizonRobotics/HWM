# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import numpy as np
import pytorch_kinematics as pk
import torch


class AlohaKinematics:
    """Encode both link6 poses in the head camera frame, followed by the twelve arm joints."""

    def __init__(self):
        root = Path(__file__).parent / "assets"
        config = json.loads((root / "kinematics.json").read_text())
        self.chain = pk.build_chain_from_urdf((root / "aloha.urdf").read_bytes())
        self.indices = config["arm_joint_indices"]
        self.links = config["end_links"]
        self.camera = torch.tensor(config["base_to_camera"], dtype=torch.float32)

    def __call__(self, qpos):
        if qpos.ndim != 2 or qpos.shape[1] != 14 or not np.isfinite(qpos).all():
            raise ValueError("Expected 14 finite ALOHA joint and gripper positions per frame")
        arms = qpos.reshape(len(qpos), 2, 7)
        joints = torch.zeros(len(qpos), len(self.chain.get_joint_parameter_names()), dtype=torch.float32)
        joints[:, self.indices] = torch.from_numpy(arms[:, :, :6])
        poses = self.chain.forward_kinematics(joints)
        eef = np.empty((len(qpos), 2, 10), dtype=np.float32)
        for side, link in enumerate(self.links):
            pose = (self.camera @ poses[link].get_matrix()).numpy()
            eef[:, side, :3] = pose[:, :3, 3]
            eef[:, side, 3:9] = pose[:, :3, :2].transpose(0, 2, 1).reshape(-1, 6)
        eef[:, :, 9] = arms[:, :, 6].clip(0, 1)
        return np.concatenate((eef.reshape(-1, 20), arms[:, :, :6].reshape(-1, 12)), axis=1)
