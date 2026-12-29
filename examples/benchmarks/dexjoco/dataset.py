# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Post-training on official rand_obj demonstrations with the current Allegro head."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from hwm.datasets.base import BaseDataset, Targets
from hwm.datasets.lerobot import LeRobotReader

from .calibration import _RAND_OBJ_CAMERA_FROM_WORLD, _RAND_OBJ_TASK_CAMERAS
from .robots import ARM_CHANNELS, palms


class Dataset(BaseDataset):
    def __init__(self, path, config):
        root = Path(path)
        official = root / "dexjoco_lerobot_datasets"
        if official.is_dir():
            root = official
        super().__init__(root, config)
        fps = self.interface["control_hz"]
        folders = sorted(path.parent.parent for path in root.glob("*/meta/info.json"))
        if root.name == "dexjoco_lerobot_datasets_rand_full" or not folders:
            raise ValueError(f"Expected the official DexJoCo rand_obj LeRobot data at {root}")
        self.palms = tuple(palms())
        episodes = []
        for path in folders:
            if path.name not in _RAND_OBJ_TASK_CAMERAS:
                raise ValueError(f"Unsupported DexJoCo task {path.name}")
            dataset = LeRobotReader(path)
            if dataset.fps != fps:
                raise ValueError(f"Unexpected dexjoco frame rate: {dataset.fps} Hz")
            count = 2 if path.name.startswith("bimanual_") else 1
            fields = dataset.info["features"]
            if fields["action"]["shape"] != [22*count] or fields["observation.state"]["shape"] != [23*count]:
                raise ValueError(f"Expected the original DexJoCo LeRobot rotvec actions in {path}")
            episodes.extend((dataset, {**episode, "uuid": f"{path.name}/{episode['episode_index']}",
                                      "num_steps": episode["length"]}) for episode in dataset.episodes)
        self.init_windows(episodes)

    def views(self, source, record, requests):
        return [source.read_video(record["episode_index"], camera, rows) if camera is not None
                else np.zeros((len(rows), 256, 320, 3), np.uint8) for camera, rows in requests]

    def targets(self, source, record, anchor, rows, n):
        data = source.read_trajectory(record["episode_index"])
        state, action = data["observation.state"], data["action"]
        task = source.path.name
        dual = task.startswith("bimanual_")
        primary = _RAND_OBJ_TASK_CAMERAS[task]
        key = {name.rsplit(".", 1)[-1]: name for name, spec in source.info["features"].items()
               if spec["dtype"] == "video"}
        cameras = (key[primary], key["wrist_left"], key["wrist_right"]) if dual else (key[primary], None, key["wrist"])
        camera = np.asarray(_RAND_OBJ_CAMERA_FROM_WORLD[primary])
        endpoints = self.interface["opening_endpoints"]
        count = 2 if dual else 1
        if state.shape != (n, 23*count) or action.shape != (n, 22*count):
            raise ValueError(f"Unexpected DexJoCo label shape in {record['uuid']}")
        active = np.zeros(self.state_dim, bool)
        values = {"state": np.zeros((1, self.state_dim), np.float32),
                  "action": np.zeros((self.horizon, self.action_dim), np.float32)}
        measured, commands = state[anchor:anchor+1], action[rows]
        for i in range(count):
            slot = 1 - i
            eef, joints = ARM_CHANNELS[slot]
            active[eef] = active[joints] = True
            pose = measured[:, 7*i:7*(i+1)]
            state_q = measured[:, 7*count+16*i:7*count+16*(i+1)]
            cmd = commands[:, 22*i:22*(i+1)]
            values["state"][:, joints] = state_q
            values["action"][:, joints] = cmd[:, 6:]
            values["state"][:, eef] = self.palms[slot].encode(
                state_q, pose[:, :3], Rotation.from_quat(pose[:, 3:7], scalar_first=True).as_matrix(),
                camera, endpoints[slot],
            )
            values["action"][:, eef] = self.palms[slot].encode(
                cmd[:, 6:], cmd[:, :3], Rotation.from_rotvec(cmd[:, 3:6]).as_matrix(),
                camera, endpoints[slot],
            )
        return Targets(cameras, source.tasks[data["task_index"][0]], **values, state_mask=active, action_mask=active)
