# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from hwm.utils.robotics.palm import Palm


ROOT = Path(__file__).parent / "assets"
SIDES = ("left", "right")
# In HWM left/right order: native pose + joints, model EEF, model finger joints.
HAND_CHANNELS = (
    (slice(26, 52), slice(0, 10), slice(20, 40)),
    (slice(0, 26), slice(10, 20), slice(40, 60)),
)


def load_hands():
    aperture = HandAperture(json.loads((ROOT / "aperture.json").read_text()))
    palms = []
    for side in SIDES:
        names = [f"{side}_finger{i}_joint{j}" for i in range(1, 6) for j in range(1, 5)]
        links = [f"{side}_palm_link", *(f"{side}_finger{i}_link1" for i in range(2, 6))]
        palms.append(Palm(ROOT / f"wuji_{side}.urdf", names, links, side))
    return aperture, palms


class HandAperture:
    """FK of pinned thumb/index tip chains, without a simulator or mesh assets."""

    def __init__(self, profile: dict):
        if profile.get("version") != "thumb_index_aperture_fk_v1":
            raise ValueError("Unsupported hand-aperture kinematics profile")
        self.profile = profile
        for side in ("left", "right"):
            spec = profile[side]
            if spec["input_dim"] not in (6, 20):
                raise ValueError("Hand-aperture profiles need native hand6 or hand20")
            if len(spec["tips"]) != 2:
                raise ValueError("Aperture profiles need exactly thumb and index tips")
            for chain in spec["tips"]:
                if len(chain["point"]) != 3 or not np.isfinite(chain["point"]).all():
                    raise ValueError("Invalid fingertip position")
                for node in chain["nodes"]:
                    matrix = np.asarray(node["transform"])
                    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                        raise ValueError("Invalid hand chain transform")
                    for joint in node["joints"]:
                        if not 0 <= joint["index"] < spec["input_dim"] or not np.isclose(
                            np.linalg.norm(joint["axis"]), 1
                        ):
                            raise ValueError("Invalid hand chain joint")

    def distance(self, joints, side: str, *, kind: str = "state") -> np.ndarray:
        if kind not in {"action", "state"}:
            raise ValueError("Hand FK needs an explicit action/state role")
        array = np.asarray(joints, np.float64)
        spec = self.profile[side]
        if array.ndim < 1 or array.shape[-1] != spec["input_dim"]:
            raise ValueError("Hand-aperture joint width does not match the profile")
        shape = array.shape[:-1]
        flat = array.reshape(-1, spec["input_dim"])
        if not np.isfinite(flat).all():
            raise ValueError("Nonfinite hand-aperture input")
        tips = []
        for chain in spec["tips"]:
            transform = np.broadcast_to(np.eye(4), (len(flat), 4, 4)).copy()
            for node in chain["nodes"]:
                transform = transform @ np.asarray(node["transform"])
                for joint in node["joints"]:
                    angle = flat[:, joint["index"]]
                    limits = joint.get("action_limits" if kind == "action" else "state_coupled_limits")
                    if limits is not None:
                        angle = np.clip(angle, *limits)
                    angle = angle - joint.get("reference", 0)
                    rotation = Rotation.from_rotvec(angle[:, None] * np.asarray(joint["axis"])).as_matrix()
                    motion = np.broadcast_to(np.eye(4), transform.shape).copy()
                    motion[:, :3, :3] = rotation
                    pivot = np.asarray(joint["position"])
                    motion[:, :3, 3] = pivot - np.einsum("bij,j->bi", rotation, pivot)
                    transform = transform @ motion
            point = np.asarray([*chain["point"], 1])
            tips.append((transform @ point)[:, :3])
        return np.linalg.norm(tips[0] - tips[1], axis=-1).reshape(shape).astype(np.float32)
