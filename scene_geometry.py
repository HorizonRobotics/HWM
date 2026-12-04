# Copyright 2026 starVLA community. Licensed under the MIT License.
"""Read camera and arm-base calibration from official Mind2Act scene assets."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

ROBOT_BASES = [f"/World/Robot{side}/Asset/base_link" for side in ("Left", "Right")]
CAMERA_OPTICAL_FROM_USD = np.diag([1, -1, -1, 1])


def transform(translation, rotation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = translation
    return result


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
                transform(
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
