# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recover Bench2Dex wrist labels from official replay geometry."""
import json

import numpy as np
from scipy.spatial.transform import Rotation

from hwm.utils.robotics.kinematics import rigid_inverse, transform


SIDES = ("left", "right")
WRISTS = ("cam_wrist_left", "cam_wrist_right")
CAMERAS = ("cam_chest", *WRISTS)


# Column-vector mapping: Isaac x forward, y left, z up -> optical right/down/forward.
OPTICAL_FROM_ISAAC = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])


def optical_pose(world_from_isaac: np.ndarray) -> np.ndarray:
    result = np.array(world_from_isaac, dtype=np.float64, copy=True)
    result[..., :3, :3] = result[..., :3, :3] @ OPTICAL_FROM_ISAAC.T
    return result


def robot_placement(source, spec, fk, qpos, names, start):
    definitions = {d["camera_id"]: d for d in json.loads(source["meta/camera_definitions"].asstr()[()])}
    jitter = json.loads(source["meta/scene_generalization_sample"].asstr()[()])["spatial"]["camera"]["cameras"]
    n = len(qpos)
    rows = np.unique(np.linspace(1, n - 1, min(n - 1, 32), dtype=int))
    extrinsics = {cam: optical_pose(source[f"cameras/{cam}/extrinsic_world_from_cam"][rows + start]) for cam in WRISTS}
    candidates = [(spec["replay_wrist_mounts"], -1)]
    if "legacy_replay_wrist_mounts" in spec:
        candidates.append((spec["legacy_replay_wrist_mounts"], 0))
    for mounts, lag in candidates:
        roots = []
        for cam in WRISTS:
            mount = {**definitions[cam], **mounts.get(cam, {})}
            perturbation = jitter.get(cam, {})
            xyz = np.asarray(mount["offset_xyz"]) + perturbation.get("offset_xyz_offset_m", [0, 0, 0])
            rpy = np.asarray(mount["offset_rpy"]) + np.deg2rad(perturbation.get("rpy_offset_deg", [0, 0, 0]))
            link = mount["parent_link"]
            root_from_camera = fk.pose(qpos[rows + lag], names, [link])[link] @ transform(xyz, rpy)
            roots.append(extrinsics[cam] @ rigid_inverse(root_from_camera))
        closure = rigid_inverse(roots[0]) @ roots[1]
        drift = rigid_inverse(roots[0][0]) @ roots[0]
        if all(np.max(np.linalg.norm(delta[:, :3, 3], axis=1)) <= 0.003
               and np.max(Rotation.from_matrix(delta[:, :3, :3]).magnitude()) <= np.deg2rad(0.5)
               for delta in (closure, drift)):
            return roots[0][0]
    raise ValueError(f"No wrist calibration passes FK closure in {source.filename}")


def wrist_links(spec):
    links = []
    for name in SIDES:
        side = spec["sides"][name]
        links.extend((side["eef_link"], *side["tip_links"]))
    return links


def wrist_targets(fk_poses, spec, frame_from_root):
    """Align both wrist poses and measure fingertip distances in FK joint order."""
    poses, openings = [], []
    for name in SIDES:
        side = spec["sides"][name]
        pose = frame_from_root @ fk_poses[side["eef_link"]]
        pose[..., :3, :3] = pose[..., :3, :3] @ np.asarray(side["eef_from_aligned"])
        thumb, index = (fk_poses[link][..., :3, 3] for link in side["tip_links"])
        poses.append(pose)
        openings.append(np.linalg.norm(thumb - index, axis=-1))
    return np.stack(poses, axis=1), np.stack(openings, axis=1)


def eef20(pose, aperture, closed, opened):
    """Flatten two [XYZ, rotation columns, aperture fraction] hand slots."""
    opening = np.clip((aperture - closed) / (opened - closed), 0, 1)
    return np.concatenate((pose[..., :3, 3], pose[..., :3, 0], pose[..., :3, 1],
                           opening[..., None]), axis=-1).reshape(-1, 20)
