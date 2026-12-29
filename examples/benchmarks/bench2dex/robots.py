# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bench2Dex robot geometry and private joint order."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path


@lru_cache(maxsize=1)
def registry():
    root = Path(__file__).parent / "assets"
    spec = json.loads((root / "embodiments.json").read_text())
    payload = (root / "statistics.json").read_bytes()
    stats = json.loads(payload)
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    if stats["registry_sha256"] != digest or not stats["complete"]:
        raise ValueError("Unmatched or incomplete Bench2Dex registry")
    offset, blocks = 20, {}
    for robot, spec_by_robot in spec["robots"].items():
        names = [name for side in ("left", "right") for name in spec_by_robot["sides"][side]["hand_joint_names"]]
        stat = stats["robots"][robot]
        if not set(names).issubset(stat["joint_names"]):
            raise ValueError(f"Missing joint statistics for {robot}")
        block = slice(offset, offset + len(names))
        blocks[robot] = block, names
        offset = block.stop
    if offset != 334:
        raise ValueError("Expected 314 private joint channels")
    return spec["robots"], stats, blocks


def robot_description(robot, spec):
    return f"Bimanual {robot} robot with {spec['hand']} dexterous hands."


def configure_processor(processor):
    """Use the same joint order for training targets, normalization and serving."""
    robots, stats, blocks = registry()
    interface = processor["interface"]
    profiles = {}
    for robot, (block, names) in blocks.items():
        stat = stats["robots"][robot]
        order = [stat["joint_names"].index(name) for name in names]
        group = {
            "indices": list(range(block.start, block.stop)),
            "center": [stat["joint_mean"][i] for i in order],
            "scale": [stat["joint_std"][i] for i in order],
        }
        interface["state"]["affine"].append(group)
        profiles[robot] = {
            "channels": [[0, 20], [block.start, block.stop]],
            "robot_embodiment": robot_description(robot, robots[robot]),
        }

    interface["action"] = interface["state"]
    processor["robot_profiles"] = profiles
    default = profiles[interface["robot"]]
    processor["sample_defaults"]["robot_embodiment"] = default["robot_embodiment"]
    active = [i for start, stop in default["channels"] for i in range(start, stop)]
    processor["active_state_indices"] = processor["active_action_indices"] = active
