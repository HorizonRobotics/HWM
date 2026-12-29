# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Post-training on HandsOn's PhysX/Wuji1 LeRobot demonstrations."""
from functools import lru_cache
import json
from pathlib import Path
import tarfile

import numpy as np
from scipy.spatial.transform import Rotation

from hwm.datasets.base import BaseDataset, Targets
from hwm.datasets.lerobot import LeRobotReader, jsonl

from .aperture import HAND_CHANNELS, SIDES, load_hands


CAMERAS = ("front", "wrist_left", "wrist_right")


class Dataset(BaseDataset):
    def __init__(self, path, config):
        root = Path(path)
        super().__init__(root, config)
        fps = self.interface["control_hz"]
        self.aperture, self.palms = load_hands()
        self.archive = root / "provenance/render_metadata.tar"
        with tarfile.open(self.archive, "r:") as archive:
            self.camera_offsets = {Path(m.name).name: (m.offset_data, m.size) for m in archive if m.isfile()}
        episodes = []
        for row in jsonl(root / "source_manifest.jsonl"):
            if row["split"] != "train":
                continue
            if (row["representation"], row["fps"]) != ("world_palm_command_eef52_v1", fps):
                raise ValueError("Expected official HandsOn world-palm commands")
            metadata = Path(row["render_metadata_path"]).name
            if metadata not in self.camera_offsets:
                raise ValueError(f"Missing recorded HandsOn camera metadata for {row['episode_index']}")
            episodes.append({
                "data_path": row["data_path"],
                "length": row["frames"],
                "uuid": row["episode_uid"],
                "num_steps": row["frames"],
                "episode_index": row["episode_index"],
                "camera_metadata": metadata,
                "active_sides": row["active_sides"],
                "prompt": row["prompt"],
                "video_paths": row["video_paths"],
            })
        reader = LeRobotReader(root, episodes=episodes)
        if reader.fps != fps:
            raise ValueError(f"Unexpected handson frame rate: {reader.fps} Hz")
        self.init_windows([(reader, record) for record in episodes])

    @lru_cache(maxsize=8)
    def camera(self, camera_metadata):
        offset, size = self.camera_offsets[camera_metadata]
        with self.archive.open("rb") as source:
            source.seek(offset)
            metadata = json.loads(source.read(size))
        # The released render pose uses OpenGL axes. HWM EEF labels use optical axes.
        camera_pose = metadata["camera_randomization"]["cameras"]["main"]["initial_pose"]
        rotation = Rotation.from_quat(camera_pose["applied_quaternion_wxyz"][0], scalar_first=True).as_matrix()
        world_to_optical = np.diag([1, -1, -1]) @ rotation.T
        return np.column_stack((world_to_optical, -world_to_optical @ camera_pose["applied_position_m"][0]))

    def views(self, source, record, requests):
        return source.read_views(record["episode_index"], requests)

    def targets(self, source, record, anchor, rows, n):
        data = source.read_trajectory(record["episode_index"], ["observation.state", "action", "timestamp"])
        state, action = data["observation.state"], data["action"]
        camera = self.camera(record["camera_metadata"])
        sides = record["active_sides"]
        if state.shape != (n, 52) or action.shape != (n, 52) or not sides or set(sides) - set(SIDES):
            raise ValueError(f"Invalid HandsOn EEF52 labels in {record['uuid']}")
        endpoints = self.interface["opening_endpoints"]
        values = {"state": np.zeros((1, self.state_dim), np.float32),
                  "action": np.zeros((self.horizon, self.action_dim), np.float32)}
        active = np.zeros(self.state_dim, bool)
        for i, side in enumerate(SIDES):
            cols, eef, joints = HAND_CHANNELS[i]
            raw_action = action[:, cols]
            # An inactive hand may supervise a hold only when the entire
            # demonstration records the same target and matching feedback.
            if side not in sides and not (np.array_equal(raw_action, state[:, cols]) and
                                          np.all(raw_action == raw_action[:1])):
                continue
            active[eef] = active[joints] = True
            for kind, raw in (("state", state[anchor:anchor+1, cols]), ("action", raw_action[rows])):
                q = raw[:, 6:]
                aperture = self.aperture.distance(q, side, kind=kind)
                values[kind][:, eef] = self.palms[i].encode(
                    q, raw[:, :3], Rotation.from_rotvec(raw[:, 3:6]).as_matrix(),
                    camera, endpoints[i], aperture,
                )
                values[kind][:, joints] = q
        return Targets(CAMERAS, record["prompt"], **values, state_mask=active, action_mask=active)
