# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Post-training on official Bench2Dex HDF5 replay demonstrations."""
from functools import lru_cache
import json
import os
from pathlib import Path

import h5py
import numpy as np

from hwm.datasets.base import BaseDataset, Targets
from hwm.datasets.hdf5 import read_views
from hwm.utils.processing import resize_with_padding

from hwm.utils.robotics.kinematics import NamedJointFK
from .geometry import CAMERAS, WRISTS, eef20, optical_pose, robot_placement, wrist_links, wrist_targets
from .robots import registry, robot_description


class Dataset(BaseDataset):
    def __init__(self, path, config):
        root = Path(path)
        if not (root / "dataset").is_dir():
            raise ValueError(f"Expected the official Bench2Dex HDF5 dataset at {root / 'dataset'}")
        self.robots, self.stats, self.blocks = registry()
        assets = os.environ.get("BENCH2DEX_ASSETS")
        self.assets = Path(assets).expanduser() if assets else root.parent / "assets"
        if not (self.assets / "Robots_p").is_dir():
            raise ValueError("Set BENCH2DEX_ASSETS to the official Bench2Dex asset directory containing Robots_p")
        tasks = {row["task"]: row["robot_key"]
                 for row in json.loads((Path(__file__).parent / "assets/tasks.json").read_text())}
        episodes = []
        for path in sorted((root / "dataset").glob("*/replay-generalization/*.hdf5")):
            task = path.parts[-3]
            if task not in tasks:
                continue
            with h5py.File(path, "r") as source:
                robot = source["meta/robot_key"].asstr()[()]
                if robot != tasks[task] or float(source["meta/effective_fps"][()]) != 20:
                    raise ValueError(f"Unexpected robot or control clock in {path}")
                steps = np.asarray(source["time/sim_step"])
                marker = int(source["meta/homing_start_sim_step"][()])
                if marker < 0 or steps.ndim != 1 or (np.diff(steps) <= 0).any():
                    raise ValueError(f"Invalid pre-homing timeline in {path}")
                stop = int(np.searchsorted(steps, marker))
                valid = source["frame_valid"][:stop] & source["action/action_valid"][:stop]
                qpos, commands = source["robot/qpos"], source["action/commanded"]
                # The first captured frame can predate the first finite teleop command.
                start = next((int(i) for i in np.flatnonzero(valid)
                              if np.isfinite(qpos[i]).all() and np.isfinite(commands[i]).all()), stop)
                if stop - start < 2 or not valid[start:].all():
                    raise ValueError(f"Invalid pre-homing command sequence in {path}")
            episodes.append((path, {"uuid": f"{task}/{path.stem}", "num_steps": stop - start - 1,
                                     "robot": robot, "start": start, "stop": stop}))
        super().__init__(root, config)
        # The final RGB/label row is a target, never a policy anchor.
        self.init_windows(episodes, action_offset=1, terminal_frame=1)

    @lru_cache(maxsize=12)
    def fk(self, robot):
        return NamedJointFK(self.assets / self.robots[robot]["urdf"])

    @lru_cache(maxsize=8)
    def trajectory(self, path, robot, start, stop):
        spec, fk = self.robots[robot], self.fk(robot)
        with h5py.File(path, "r") as source:
            names = source["robot/joint_names"].asstr()[:].tolist()
            commands = source["action/action_names"].asstr()[:].tolist()
            if (len(set(names)) != len(names) or set(names) != set(spec["full_joint_names"])
                    or len(commands) != len(names) or set(commands) != set(names)):
                raise ValueError(f"Unexpected joint schema in {path}")
            if (source["action/action_type"].asstr()[()], source["action/control_mode"].asstr()[()]) != (
                "absolute", "joint_position",
            ):
                raise ValueError(f"Expected absolute joint commands in {path}")
            state = source["robot/qpos"][start:stop].astype(np.float64)
            action = source["action/commanded"][start:stop].astype(np.float64)[:, [commands.index(j) for j in names]]
            if state.shape != action.shape or not np.isfinite(state).all() or not np.isfinite(action).all():
                raise ValueError(f"Invalid joint trajectory in {path}")
            world_from_root = robot_placement(source, spec, fk, state, names, start)
            cameras = optical_pose(source["cameras/cam_chest/extrinsic_world_from_cam"][start:stop]).astype(np.float32)
            instruction = source["meta/instruction"].asstr()[()].strip()
        return state, action, names, world_from_root, cameras, instruction

    def views(self, path, record, requests):
        def prepare(camera, image):
            if camera in WRISTS:
                angle = self.robots[record["robot"]].get("wrist_rotations", (0, 0))[WRISTS.index(camera)]
                image = np.rot90(image, angle)
            return resize_with_padding(image)

        return read_views(path, requests, "cameras/{camera}/rgb", start=record["start"], prepare=prepare)

    def targets(self, path, record, anchor, rows, n):
        robot = record["robot"]
        state, action, joint_names, world_from_root, cameras, instruction = self.trajectory(
            path, robot, record["start"], record["stop"],
        )
        spec, fk = self.robots[robot], self.fk(robot)
        block, names = self.blocks[robot]
        joint_columns = [joint_names.index(name) for name in names]
        stat = self.stats["robots"][robot]
        closed, opened = np.asarray(stat["closed_m"]), np.asarray(stat["open_m"])
        camera = np.linalg.inv(cameras[anchor].astype(np.float64))
        values = {}
        active = np.zeros(self.state_dim, bool)
        active[:20] = active[block] = True
        links = wrist_links(spec)
        for kind, joints in (("state", state[anchor:anchor+1]), ("action", action[rows])):
            world_pose, aperture = wrist_targets(fk.pose(joints, joint_names, links), spec, world_from_root)
            # Preserve the recorded replay precision before changing frames.
            pose = camera @ world_pose.astype(np.float32)
            value = np.zeros((len(joints), self.interface[kind]["size"]), np.float32)
            value[:, :20] = eef20(pose, aperture.astype(np.float32), closed, opened)
            value[:, block] = joints[:, joint_columns]
            values[kind] = value
        return Targets(CAMERAS, instruction, **values, state_mask=active, action_mask=active,
                       embodiment=robot_description(robot, spec))
