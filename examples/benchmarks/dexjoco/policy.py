# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Map measured Allegro poses and predicted hand targets to DexJoCo channels."""

import numpy as np
from scipy.spatial.transform import Rotation

from .robots import ARM_CHANNELS


def native_action(right_left):
    poses, joints = [], []
    for row in right_left:
        quat = Rotation.from_rotvec(row[3:6]).as_quat()[[3, 0, 1, 2]]
        poses.append(np.r_[row[:3], quat])
        joints.append(row[6:])
    return np.concatenate(poses + joints).astype(np.float32)


def predict_actions(client, history, obs, images, hands, slots, camera, prompt, tick, seed):
    cfg = client.interface.config
    state = np.zeros(52, dtype=np.float32)
    raw = np.asarray(obs["state"])
    for i, slot in enumerate(slots):
        offset = 7 * len(slots) + 16*i
        joints = raw[offset:offset+16]
        position = raw[7*i:7*i+3]
        quat = raw[7*i+3:7*i+7]
        rotation = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
        eef, fingers = ARM_CHANNELS[slot]
        state[eef] = hands[slot].encode(joints[None], position[None], rotation[None], camera,
                                       cfg["opening_endpoints"][slot])[0]
        state[fingers] = joints
    request = history.request(images, prompt, state, tick, seed)
    chunk, = client.predict([request])
    chunk = chunk[client.interface.rows()]
    right_left = []
    for slot in slots:
        eef, fingers = ARM_CHANNELS[slot]
        right_left.append(hands[slot].decode(chunk[:, eef], chunk[:, fingers], camera))
    return zip(*right_left, strict=True)
