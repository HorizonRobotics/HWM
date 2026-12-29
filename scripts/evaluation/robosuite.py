# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Robosuite camera and Panda tool frames shared by LIBERO and RoboCasa."""

from dataclasses import dataclass

import numpy as np

from hwm.utils.robotics.geometry import pose


def camera_to_world(sim, name):
    from robosuite.utils.camera_utils import get_camera_extrinsic_matrix

    return get_camera_extrinsic_matrix(sim, name)


@dataclass
class PandaToolFrames:
    body_to_site: np.ndarray
    observed_to_tool: np.ndarray
    site_to_tool: np.ndarray

    @classmethod
    def from_sim(cls, sim, robot):
        gripper = robot.gripper
        hand = robot.robot_model.eef_name
        if isinstance(gripper, dict):
            gripper, hand = gripper["right"], hand["right"]
        site = gripper.important_sites["grip_site"]
        model, data = sim.model, sim.data
        housing_xyz = np.asarray(data.get_body_xpos(gripper.root_body))
        tcp_xyz = np.asarray(data.get_site_xpos(site))
        hand_rot = data.get_body_xmat(hand).reshape(3, 3)
        site_rot = data.get_site_xmat(site).reshape(3, 3)
        joint = model.joint_name2id(gripper.joints[0])
        if model.jnt_type[joint] != 2:
            raise ValueError("Panda EEF20 needs a prismatic first finger joint")
        x = data.body_xmat[model.jnt_bodyid[joint]].reshape(3, 3) @ model.jnt_axis[joint]
        z = tcp_xyz - housing_xyz
        if np.linalg.norm(z) < 1e-6:
            raise ValueError("Panda EEF20 housing and grip site coincide")
        z = z / np.linalg.norm(z)
        y = np.cross(z, x)
        if np.linalg.norm(y) < 1e-6:
            raise ValueError("Panda EEF20 jaw axis and approach are collinear")
        y /= np.linalg.norm(y)
        aligned = pose(housing_xyz, np.column_stack((np.cross(y, z), y, z)))
        return cls(hand_rot.T @ site_rot,
                   np.linalg.solve(pose(tcp_xyz, hand_rot), aligned),
                   np.linalg.solve(pose(tcp_xyz, site_rot), aligned))
