# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert a native hand root and finger joints to the trained palm frame."""
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import rotation6d
from .kinematics import NamedJointFK, rigid_inverse


class Palm:
    def __init__(self, path, names, landmarks, side):
        self.fk = NamedJointFK(path)
        self.names, self.links = names, landmarks
        self.sign = -1 if side == "left" else 1

    def local(self, joints):
        fk = self.fk.pose(joints, self.names, self.links)
        wrist, index, middle, ring, pinky, *tips = (fk[link][:, :3, 3] for link in self.links)
        x = ((index + middle + ring) / 3 - wrist) * self.sign
        z = np.cross(index - wrist, pinky - wrist) * self.sign
        y = np.cross(z, x)
        rows = []
        for axis in (y, z):
            norm = np.linalg.norm(axis, axis=-1, keepdims=True)
            if np.any(norm < 1e-8):
                raise ValueError("Degenerate URDF palm anatomy")
            rows.append(axis / norm)
        y, z = rows
        return wrist, np.stack((np.cross(y, z), y, z), axis=-1), tips

    def encode(self, joints, xyz, rotation, camera, endpoints, aperture=None):
        offset, alignment, tips = self.local(joints)
        optical_rotation = camera[:3, :3] @ rotation
        xyz = xyz @ camera[:3, :3].T + camera[:3, 3] + (optical_rotation @ offset[..., None])[..., 0]
        rotation = optical_rotation @ alignment
        if aperture is None:
            aperture = np.linalg.norm(tips[0] - tips[1], axis=1)
        closed, opened = endpoints
        if opened <= closed:
            raise ValueError("Invalid trained thumb/index aperture bounds")
        opening = np.clip((aperture - closed) / (opened - closed), 0, 1)
        return np.column_stack((xyz, rotation[..., 0], rotation[..., 1], opening))

    def decode(self, eef, joints, camera):
        offset, alignment, _ = self.local(joints)
        orientation = rotation6d(eef[:, 3:9]) @ alignment.transpose(0, 2, 1)
        origin = eef[:, :3] - (orientation @ offset[..., None])[..., 0]
        inv = rigid_inverse(camera)
        xyz = origin @ inv[:3, :3].T + inv[:3, 3]
        rotvec = Rotation.from_matrix(inv[:3, :3] @ orientation).as_rotvec()
        return np.column_stack((xyz, rotvec, joints))
