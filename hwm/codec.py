import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .state import EEF20Normalizer, encode_state

GEOMETRY_SCHEMA = "mind2act_x5_link6_optical_v1"
ENCODING = "mind2act_eef20_joint12_v1"
FPS = 30
CAMERAS = {"main": "head", "left_wrist": "left_wrist", "right_wrist": "right_wrist"}
JOINTS = (*range(6), *range(7, 13))
GRIPPERS = (6, 13)
LINK6_TO_POLICY_AXES = np.diag([1, -1, -1])


def checked_geometry(matrix) -> np.ndarray:
    """Optical-camera-from-base transforms in left/right order."""
    x = np.asarray(matrix, np.float64)
    if (
        x.shape != (2, 4, 4)
        or not np.isfinite(x).all()
        or not np.allclose(x[:, 3], [0, 0, 0, 1])
        or not np.allclose(
            x[:, :3, :3] @ x[:, :3, :3].transpose(0, 2, 1), np.eye(3), atol=1e-5
        )
        or not np.allclose(np.linalg.det(x[:, :3, :3]), 1, atol=1e-5)
    ):
        raise ValueError(
            "Mind2Act requires two calibrated camera_from_arm_base rigid transforms"
        )
    return x


class Mind2ActGeometry:
    """Pinned ARX X5A FK and optical camera calibration from the official scenes."""

    def __init__(self, geometry_path):
        record = json.loads(Path(geometry_path).read_text())
        if record["schema"] != GEOMETRY_SCHEMA:
            raise ValueError("Unexpected Mind2Act calibration schema")
        self.base_from_joints = np.asarray(
            record["x5"]["parent_from_joint"], np.float64
        )
        self.joint_from_links = np.asarray(record["x5"]["joint_from_child"], np.float64)
        self.axes = np.asarray(record["x5"]["axes"], np.float64)
        if (
            self.base_from_joints.shape != (6, 4, 4)
            or self.joint_from_links.shape != (6, 4, 4)
            or self.axes.shape != (6, 3)
            or not np.isfinite([self.base_from_joints, self.joint_from_links]).all()
            or not np.allclose(np.linalg.norm(self.axes, axis=1), 1)
        ):
            raise ValueError("Invalid Mind2Act X5 chain geometry")

    def physical_eef(
        self, native: np.ndarray, camera_from_base: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        angles = native[:, JOINTS].reshape(-1, 2, 6)
        pose = np.broadcast_to(camera_from_base, (len(angles), 2, 4, 4))
        for j in range(6):
            spin = np.broadcast_to(np.eye(4), pose.shape).copy()
            spin[..., :3, :3] = (
                Rotation.from_rotvec(angles[..., j].reshape(-1, 1) * self.axes[j])
                .as_matrix()
                .reshape(len(angles), 2, 3, 3)
            )
            pose = pose @ self.base_from_joints[j] @ spin @ self.joint_from_links[j]
        return pose[..., :3, 3], pose[..., :3, :3] @ LINK6_TO_POLICY_AXES

    def labels(self, native, camera_from_base):
        native = np.asarray(native, np.float32)
        if native.ndim != 2 or native.shape[1] != 14 or not np.isfinite(native).all():
            raise ValueError("Mind2Act requires finite [T,14] absolute controls")
        xyz, rotation = self.physical_eef(native, checked_geometry(camera_from_base))
        opening = native[:, GRIPPERS]
        quaternion = (
            Rotation.from_matrix(rotation.reshape(-1, 3, 3)).as_quat().reshape(-1, 2, 4)
        )
        return np.concatenate(
            (np.clip(opening, 0, 1)[..., None], xyz, quaternion[..., [3, 0, 1, 2]]),
            axis=-1,
        ).astype(np.float32)


class Mind2ActJointTargets:
    def __init__(self, stats):
        self.mean, self.std = (
            np.asarray(stats[key], np.float32) for key in ("mean", "std")
        )
        if (
            self.mean.shape != (12,)
            or self.std.shape != (12,)
            or not np.isfinite([self.mean, self.std]).all()
            or np.any(self.std <= 1e-4)
        ):
            raise ValueError(
                "Mind2Act requires twelve finite joint means and positive scales"
            )

    def append(self, sample, key, native):
        mask = np.repeat(sample[key + "_dim_mask"][:, [0, 10]], 6, axis=1)
        sample["specified_" + key] = np.where(
            mask, (native[:, JOINTS] - self.mean) / self.std, 0
        ).astype(np.float32)
        sample["specified_" + key + "_dim_mask"] = mask
        sample["action_encoding"] = ENCODING


class Mind2ActPolicyCodec:
    def __init__(self, config):
        self.geometry = Mind2ActGeometry(config["mind2act_geometry"])
        self.normalizer = EEF20Normalizer(**config["eef20"])
        self.joints = Mind2ActJointTargets(config["joint_stats"])
        self.horizon = int(config["action_horizon"])

    def prepare_observation(self, example):
        state = np.asarray(example["state"], np.float32).reshape(1, 14)
        pose = self.geometry.labels(state, example["camera_from_base"])
        labels = encode_state(pose, self.normalizer)
        self.joints.append(labels, "state", state)
        return {
            **example,
            "state": labels["state"],
            "state_dim_mask": labels["state_dim_mask"],
            "specified_state": labels["specified_state"],
            "specified_state_dim_mask": labels["specified_state_dim_mask"],
            "action_dim_mask": np.ones((self.horizon, 20), bool),
            "specified_action_dim_mask": np.ones((self.horizon, 12), bool),
        }

    def unpack_prediction(self, example, prediction):
        value = np.asarray(prediction, np.float32)
        if value.ndim != 2 or value.shape[1] != 32 or not np.isfinite(value).all():
            raise ValueError("Mind2Act requires finite [H,32] EEF20 + joint12 outputs")
        physical = self.normalizer.denormalize(
            value[:, :20], np.ones_like(value[:, :20], bool)
        )
        result = np.empty((len(value), 14), np.float32)
        result[:, JOINTS] = value[:, 20:] * self.joints.std + self.joints.mean
        result[:, GRIPPERS] = np.clip(physical[:, [9, 19]], 0, 1)
        return result
