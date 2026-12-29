# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live URDF state and arm-only IK for the official Bench2Dex runner."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from hwm.utils.robotics.geometry import rotation6d
from hwm.utils.robotics.kinematics import NamedJointFK, rigid_inverse
from scripts.evaluation.history import History
from .geometry import CAMERAS, SIDES, eef20, optical_pose, wrist_links, wrist_targets
from .ik import ArmIK
from .robots import registry


FORMAT = "bench2dex_eef20_private_hands_v1"


class Bench2DexPolicy:
    uses_raw_observation = True
    returns_action_chunks = True

    def __init__(self, client, robot_key, assets, model_seed):
        client.interface.require("bench2dex", {FORMAT: 334}, {FORMAT: 334}, 3)
        cfg = client.interface.config
        if (cfg["control_hz"], cfg["action_hz"], cfg["execute_steps"], cfg["history"]["stride"]) != (20, 20, 20, 20):
            raise ValueError("Bench2Dex requires 20 Hz control, 20 actions per request and 1 Hz history")
        if cfg["robot"] != robot_key:
            raise ValueError(f"The HWM server is configured for {cfg['robot']}, requested {robot_key}")
        robots, stats, blocks = registry()
        self.client, self.model_seed = client, model_seed
        self.spec = robots[robot_key]
        self.block, self.joints = blocks[robot_key]
        stat = stats["robots"][robot_key]
        self.closed, self.opened = (np.asarray(stat[key]) for key in ("closed_m", "open_m"))
        self.fk = NamedJointFK(Path(assets) / self.spec["urdf"])
        self.ik = ArmIK(self.fk, self.spec)
        self.reset_model()

    def reset_model(self, seed=0):
        self.history = History(self.client.interface)
        self.tick = 0
        self.seed = f"{self.model_seed}/{seed}"
        self.current = None

    def observe(self, frames, robot, instruction, limits):
        q = robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float64)
        names = list(robot.joint_names)
        if set(names) != set(self.spec["full_joint_names"]) or len(names) != len(set(names)):
            raise ValueError("Live simulator joint names differ from the Bench2Dex robot registry")
        links = wrist_links(self.spec) + [self.spec["sides"][side]["arm_endpoint_link"] for side in SIDES]
        fk = self.fk.pose(q[None], names, links)
        roots = []
        for side in SIDES:
            link = self.spec["sides"][side]["arm_endpoint_link"]
            index = list(robot.body_names).index(link)
            world = np.eye(4)
            world[:3, 3] = robot.data.body_pos_w[0, index].detach().cpu().numpy()
            quat = robot.data.body_quat_w[0, index].detach().cpu().numpy()
            world[:3, :3] = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
            roots.append(world @ rigid_inverse(fk[link][0]))
        closure = rigid_inverse(roots[0]) @ roots[1]
        if np.linalg.norm(closure[:3, 3]) > .004 or Rotation.from_matrix(closure[:3, :3]).magnitude() > np.deg2rad(1):
            raise ValueError("Bench2Dex live USD and URDF arm roots disagree")

        def field(frame, key):
            return frame[key] if isinstance(frame, dict) else getattr(frame, key)

        camera = optical_pose(field(frames["cam_chest"], "extrinsic_world_from_cam"))
        images = [field(frames[cam], "rgb") for cam in CAMERAS]
        self.history.add(images[0])
        state = np.zeros(334, dtype=np.float32)
        state[self.block] = q[[names.index(name) for name in self.joints]]
        pose, aperture = wrist_targets(fk, self.spec, rigid_inverse(camera) @ roots[0])
        state[:20] = eef20(pose, aperture, self.closed, self.opened)[0]
        self.current = self.history.request(images, instruction, state, self.tick, self.seed)
        self.reference, self.names = q, names
        self.root_from_camera = rigid_inverse(roots[0]) @ camera
        lo, hi = limits["hard"]
        self.limits = {name: [float(lo[i]), float(hi[i])] for i, name in enumerate(names)}
        self.tick += 1
        return self.current

    def update_obs(self, observation):
        # The official observation hook runs on each camera tick.
        pass

    def get_action(self, observation):
        actions, = self.client.predict([self.current])
        actions = actions[self.client.interface.rows()]
        commands = np.broadcast_to(self.reference, (len(actions), len(self.names))).copy()
        columns = {name: i for i, name in enumerate(self.names)}
        commands[:, [columns[name] for name in self.joints]] = actions[:, self.block]
        pending = {name: joint["mimic"] for name, joint in self.fk.joints.items()
                   if joint["mimic"] is not None and name in columns}
        while pending:
            ready = [name for name, rule in pending.items() if rule[0] not in pending]
            if not ready:
                raise ValueError("Cyclic URDF mimic controls")
            for name in ready:
                source, scale, offset = pending.pop(name)
                commands[:, columns[name]] = commands[:, columns[source]] * scale + offset
        eef = actions[:, :20].reshape(-1, 2, 10)
        targets = np.tile(np.eye(4), (*eef.shape[:2], 1, 1))
        targets[..., :3, 3] = eef[..., :3]
        targets[..., :3, :3] = rotation6d(eef[..., 3:9])
        result, _ = self.ik.solve(self.root_from_camera @ targets, commands, self.names, self.reference,
                                  joint_position_limits=self.limits)
        return result.astype(np.float32)
