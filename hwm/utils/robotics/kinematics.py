# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Named-joint forward kinematics for robot arms and hands.

URDF assets are read in place. No simulator, meshes or CUDA are required.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def rigid_inverse(transform: np.ndarray) -> np.ndarray:
    result = np.zeros_like(transform)
    result[..., :3, :3] = transform[..., :3, :3].swapaxes(-1, -2)
    result[..., :3, 3] = -(result[..., :3, :3] @ transform[..., :3, 3, None])[..., 0]
    result[..., 3, 3] = 1
    return result


def transform(xyz=(0, 0, 0), rpy=(0, 0, 0)) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    result[:3, 3] = xyz
    return result


class NamedJointFK:
    """Vectorized URDF FK using names, including mimic and prismatic joints."""

    def __init__(self, path: str | Path):
        xml = ET.parse(path).getroot()
        # The published Schunk URDF repeats fixed fingertip leaf names on both hands.
        # Qualify only these terminal leaves; never alter the physical joint tree.
        children = [n.find("child").attrib["link"] for n in xml.findall("joint")]
        parents = {n.find("parent").attrib["link"] for n in xml.findall("joint")}
        duplicates = {n for n in children if children.count(n) > 1}
        if duplicates & parents:
            raise ValueError(f"Ambiguous nonterminal URDF links: {duplicates & parents}")
        self.links = {node.attrib["name"] for node in xml.findall("link")} - duplicates
        for node in xml.findall("joint"):
            child = node.find("child")
            if child.attrib["link"] in duplicates:
                child.attrib["link"] = node.find("parent").attrib["link"] + "__" + child.attrib["link"]
                self.links.add(child.attrib["link"])
        self.joints = {}
        self.parent = {}
        for node in xml.findall("joint"):
            name = node.attrib["name"].replace(".", "_")
            if name in self.joints:
                if node.attrib["type"] != "fixed":
                    raise ValueError(f"Joint name sanitation collision: {name}")
                name = name + "__" + node.find("child").attrib["link"]
            origin, axis, mimic = node.find("origin"), node.find("axis"), node.find("mimic")
            limit = node.find("limit")
            xyz = np.fromstring(origin.get("xyz", "0 0 0") if origin is not None else "0 0 0", sep=" ")
            rpy = np.fromstring(origin.get("rpy", "0 0 0") if origin is not None else "0 0 0", sep=" ")
            direction = np.fromstring(axis.get("xyz", "1 0 0") if axis is not None else "1 0 0", sep=" ")
            if node.attrib["type"] != "fixed":
                if np.linalg.norm(direction) < 1e-8:
                    raise ValueError(f"Zero joint axis: {name}")
                direction /= np.linalg.norm(direction)
            entry = dict(
                name=name,
                kind=node.attrib["type"],
                limits=(
                    (-np.inf, np.inf)
                    if node.attrib["type"] == "continuous" or limit is None
                    else (float(limit.get("lower", "-inf")), float(limit.get("upper", "inf")))
                ),
                parent=node.find("parent").attrib["link"],
                child=node.find("child").attrib["link"],
                fixed=transform(xyz, rpy),
                axis=direction,
                mimic=(
                    None
                    if mimic is None
                    else (
                        mimic.attrib["joint"].replace(".", "_"),
                        float(mimic.get("multiplier", 1)),
                        float(mimic.get("offset", 0)),
                    )
                ),
            )
            self.joints[name] = entry
            self.parent[entry["child"]] = name
        self.roots = self.links - set(self.parent)
        if len(self.roots) != 1:
            raise ValueError(f"Expected one connected URDF root: {self.roots}")

    def resolve_link(self, name: str) -> str:
        matches = [link for link in self.links if link.replace(".", "_") == name.replace(".", "_")]
        if len(matches) != 1:
            raise ValueError(f"Missing/ambiguous link {name}")
        return matches[0]

    def ancestors(self, link):
        result = []
        while link in self.parent:
            joint = self.joints[self.parent[link]]
            result.append(joint)
            link = joint["parent"]
        return result[::-1]

    def pose(self, q: np.ndarray, joint_names: list[str], links: list[str]) -> dict[str, np.ndarray]:
        q = np.asarray(q, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != len(joint_names) or len(set(joint_names)) != len(joint_names):
            raise ValueError("Expected [T,D] joints with unique column names")
        columns = {name.replace(".", "_"): q[:, i] for i, name in enumerate(joint_names)}

        def values(joint, visited=()):
            name = joint["name"]
            if name in columns:
                return columns[name]
            if name in visited:
                raise ValueError("Cyclic URDF mimic rules")
            if joint["mimic"] is not None:
                source, mult, offset = joint["mimic"]
                return values(self.joints[source], (*visited, name)) * mult + offset
            raise ValueError(f"Missing FK joint {name}; refusing a silent zero default")

        cache = {next(iter(self.roots)): np.broadcast_to(np.eye(4), (len(q), 4, 4))}
        result = {}
        for requested in links:
            link = self.resolve_link(requested)
            for joint in self.ancestors(link):
                if joint["child"] in cache:
                    continue
                pose = cache[joint["parent"]] @ joint["fixed"]
                if joint["kind"] != "fixed":
                    value = values(joint)
                    moving = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
                    if joint["kind"] in {"revolute", "continuous"}:
                        moving[:, :3, :3] = Rotation.from_rotvec(value[:, None] * joint["axis"]).as_matrix()
                    elif joint["kind"] == "prismatic":
                        moving[:, :3, 3] = value[:, None] * joint["axis"]
                    else:
                        raise ValueError(f"Unsupported URDF joint type {joint['kind']}")
                    pose = pose @ moving
                cache[joint["child"]] = pose
            result[requested] = cache[link]
        return result
