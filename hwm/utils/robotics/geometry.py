# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np


def pose(position, rotation):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = position
    return matrix


def encode_eef20(camera, native, tool, openness):
    target = np.linalg.solve(camera, native @ tool)
    state = np.zeros((1, 20), dtype=np.float32)
    state[0, 10:13] = target[:3, 3]
    state[0, 13:19] = target[:3, :2].T.reshape(6)
    state[0, 19] = np.clip(openness, 0, 1)
    return state


def rotation6d(values, *, eps=1e-8):
    first, second = values[..., :3], values[..., 3:]
    f_norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(f_norm < eps):
        raise ValueError("Degenerate first rotation column")
    first = first / f_norm
    second = second - np.sum(first * second, axis=-1, keepdims=True) * first
    s_norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(s_norm < eps):
        raise ValueError("Degenerate second rotation column")
    second = second / s_norm
    return np.stack((first, second, np.cross(first, second)), axis=-1)
