# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Post-training on the official Mind2Act ARX X5 demonstrations."""
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np

from hwm.datasets.base import BaseDataset, Targets
from hwm.datasets.hdf5 import read_views

from .scene_geometry import Geometry, OPEN


CAMERAS = ("head", "left_wrist", "right_wrist")
PARTS = ("left_arm_joint_states", "left_ee_joint_states", "right_arm_joint_states", "right_ee_joint_states")

# Standard station transforms from the left and right X5 bases to the head camera's optical frame.
# The official HDF5 reader applies this station calibration to every task, including DR3.
CAMERA_FROM_BASE = (
    (
        (2.220446049250313e-16, -1.0, 0.0, -0.3),
        (-0.8660254037844387, -1.922962686383564e-16, -0.49999999999999994, 0.3061410161513777),
        (0.4999999999999999, 1.1102230246251563e-16, -0.8660254037844387, 0.4502517942549503),
        (0.0, 0.0, 0.0, 1.0),
    ),
    (
        (2.220446049250313e-16, -1.0, 0.0, 0.3),
        (-0.8660254037844387, -1.922962686383564e-16, -0.49999999999999994, 0.3061410161513777),
        (0.4999999999999999, 1.1102230246251563e-16, -0.8660254037844387, 0.4502517942549503),
        (0.0, 0.0, 0.0, 1.0),
    ),
)


class Dataset(BaseDataset):
    def __init__(self, path, config):
        root = Path(path)
        super().__init__(root, config)
        fps = self.interface["control_hz"]
        if not (root / "data").is_dir():
            raise ValueError(f"Expected the official Mind2Act HDF5 dataset at {root / 'data'}")
        chain = Path(__file__).parent / "assets/x5-link6.json"
        self.geometry = Geometry(chain, CAMERA_FROM_BASE)
        episodes = []
        for path in sorted((root / "data").glob("*/*/*/episode.hdf5")):
            with h5py.File(path, "r") as source:
                length = len(source["state/" + PARTS[0]])
                if int(source["additional_info/frequency"][()]) != fps or length < 2:
                    raise ValueError(f"Invalid Mind2Act clock or episode length in {path}")
                if any(source[f"vision/cam_{camera}/colors"].shape != (length,) for camera in CAMERAS):
                    raise ValueError(f"Mind2Act cameras differ from the control timeline in {path}")
            episodes.append((path, {"uuid": path.parent.name, "num_steps": length}))
        self.init_windows(episodes)

    @lru_cache(maxsize=8)
    def trajectory(self, path, n):
        data = {}
        with h5py.File(path, "r") as source:
            for kind in ("state", "action"):
                columns = [source[f"{kind}/{part}"][:] for part in PARTS]
                if [col.shape for col in columns] != [(n, 6), (n, 1), (n, 6), (n, 1)]:
                    raise ValueError(f"Invalid Mind2Act {kind} in {path}")
                data[kind] = np.concatenate(columns, axis=1).astype(np.float32, copy=False)
            instruction, = source["instructions"].asstr()[:]
            data["instruction"] = instruction
        # Commands from this release are already aligned four physics ticks ahead.
        return data

    def views(self, path, record, requests):
        return read_views(path, requests, "vision/cam_{camera}/colors")

    def targets(self, path, record, anchor, rows, n):
        data = self.trajectory(path, n)
        values = {}
        for kind, indices in (("state", [anchor]), ("action", rows)):
            window = data[kind][indices]
            # Training values span 0..44 mm and inference uses the -10..44 mm range.
            window[:, OPEN] = (window[:, OPEN] * .044 + .010) / .054
            values[kind] = np.stack([self.geometry.state(row) for row in window])
        return Targets(CAMERAS, data["instruction"], **values)
