# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mind2Act X5 state encoding and camera calibration from official scene assets."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from hwm.utils.robotics.geometry import pose

ROBOT_BASES = [f"/World/Robot{side}/Asset/base_link" for side in ("Left", "Right")]
CAMERA_OPTICAL_FROM_USD = np.diag([1, -1, -1, 1])
JOINTS = [*range(6), *range(7, 13)]
OPEN = [6, 13]


class Geometry:
    def __init__(self, chain, camera_from_base):
        config = json.loads(chain.read_text())
        if config["schema"] != "mind2act_x5_link6_optical_v1":
            raise ValueError("Unexpected Mind2Act X5 geometry schema")
        self.parent = np.asarray(config["x5"]["parent_from_joint"])
        self.child = np.asarray(config["x5"]["joint_from_child"])
        self.axes = np.asarray(config["x5"]["axes"])
        self.camera = np.asarray(camera_from_base, dtype=float)
        if (self.parent.shape != (6, 4, 4) or self.child.shape != (6, 4, 4)
                or self.axes.shape != (6, 3) or self.camera.shape != (2, 4, 4)
                or not np.isfinite(self.camera).all() or not np.allclose(self.camera[:, 3], [0, 0, 0, 1])
                or not np.allclose(np.linalg.det(self.camera[:, :3, :3]), 1)
                or not np.allclose(self.camera[:, :3, :3] @ self.camera[:, :3, :3].transpose(0, 2, 1), np.eye(3))):
            raise ValueError("Invalid Mind2Act X5 chain or camera calibration")

    def state(self, state):
        joints = state[JOINTS].reshape(2, 6)
        pose = self.camera
        for i, (parent, child, axis) in enumerate(zip(self.parent, self.child, self.axes, strict=True)):
            spin = np.repeat(np.eye(4)[None], 2, axis=0)
            spin[:, :3, :3] = Rotation.from_rotvec(joints[:, i, None] * axis).as_matrix()
            pose = pose @ parent @ spin @ child
        axes = pose[:, :3, :3] @ np.diag([1, -1, -1])
        eef = np.column_stack((pose[:, :3, 3], axes[:, :, 0], axes[:, :, 1], np.clip(state[OPEN], 0, 1)))
        return np.r_[eef.ravel(), state[JOINTS]].astype(np.float32)


def asset(root: Path, mapping: dict, key: str) -> Path:
    path = root / mapping[key]
    if not path.is_file():
        raise FileNotFoundError(f"Official asset {key!r} missing: {path}")
    return path


def explicit_mounts(spec: dict, root: Path, upstream: Path):
    task, config = spec["task_id"], spec["config"]
    if task == "CP06":
        key = next(
            (
                key
                for key in ("training_geometry_proof", "source_station_proof")
                if key in spec["assets"]
            ),
            None,
        )
        if key:
            proof = json.loads(asset(root, spec["assets"], key).read_text())
            if "station_robots" in proof:
                return proof["station_robots"]
    if task == "CP09":
        return json.loads((upstream / "task/CP09/config/station.json").read_text())[
            "robots"
        ]
    if task == "M1":
        return config["manifest"]["station"]["robots"]
    if task == "DR2":
        return config["station_robots"]
    return None


@lru_cache(maxsize=256)
def read_stage(path: Path, camera_path: str):
    from pxr import Usd, UsdGeom

    mask = Usd.StagePopulationMask()
    for prim_path in [camera_path, *ROBOT_BASES]:
        mask.Add(prim_path)
    stage = Usd.Stage.OpenMasked(str(path), mask, load=Usd.Stage.LoadNone)
    if UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
        raise ValueError(f"Stage must use metres: {path}")
    cache = UsdGeom.XformCache()
    camera = UsdGeom.Camera(stage.GetPrimAtPath(camera_path))
    if not camera:
        raise ValueError(f"Missing head camera {camera_path}: {path}")
    world_from_camera = np.array(cache.GetLocalToWorldTransform(camera.GetPrim())).T
    bases = []
    for prim_path in ROBOT_BASES:
        prim = stage.GetPrimAtPath(prim_path)
        if not prim:
            raise ValueError(f"Missing X5 frame {prim_path}: {path}")
        bases.append(np.array(cache.GetLocalToWorldTransform(prim)).T)
    return world_from_camera, np.stack(bases)


def read_geometry(spec: dict, root: Path, upstream: Path):
    assets, config = spec["assets"], spec["config"]
    key = "scene" if "scene" in assets else "station"
    camera_path = (
        config.get("cameras", {}).get("head", {}).get("path", "/World/HeadCamera")
    )
    world_from_camera, world_from_bases = read_stage(
        asset(root, assets, key).resolve(), camera_path
    )
    mounts = explicit_mounts(spec, root, upstream)
    if mounts is not None:
        mounts = {entry["name"]: entry for entry in mounts}
        world_from_bases = np.stack(
            [
                pose(
                    mounts[side]["position"],
                    Rotation.from_euler(
                        "xyz", mounts[side]["euler_deg"], degrees=True
                    ).as_matrix(),
                )
                for side in ("Left", "Right")
            ]
        )
    return CAMERA_OPTICAL_FROM_USD @ np.linalg.inv(world_from_camera) @ world_from_bases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    geometry = read_geometry(spec, args.asset_root, args.upstream)
    args.output.write_text(json.dumps(geometry.tolist(), indent=2) + "\n")


if __name__ == "__main__":
    main()
