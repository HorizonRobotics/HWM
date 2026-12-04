from __future__ import annotations

import numpy as np
import torch

from .affine import apply_scalar_scale_shift, unapply_scalar_scale_shift

EEF20_ENCODING = "eef_gripper_shared_20_v1"
XYZ = (0, 1, 2, 10, 11, 12)
GRIPPER = (9, 19)
NORMALIZED_DIMS = XYZ + GRIPPER


class EEF20Normalizer:
    """Normalize the position and gripper channels of an EEF20 observation."""

    def __init__(self, xyz_stats, gripper_stats):
        self.xyz_mean, self.xyz_std = [
            np.asarray(xyz_stats[key], np.float32) for key in ("mean", "std")
        ]
        self.grip_mean, self.grip_std = [
            np.asarray(gripper_stats[key], np.float32) for key in ("mean", "std")
        ]
        for mean, std, size in (
            (self.xyz_mean, self.xyz_std, 6),
            (self.grip_mean, self.grip_std, 2),
        ):
            if (
                mean.shape != (size,)
                or std.shape != (size,)
                or not np.isfinite([mean, std]).all()
                or (std <= 0).any()
            ):
                raise ValueError(
                    "EEF20 needs finite nondegenerate normalization statistics"
                )
        self.scale_shift = np.stack(
            (np.r_[self.xyz_std, self.grip_std], np.r_[self.xyz_mean, self.grip_mean]),
            axis=-1,
        )

    def normalize(self, physical, valid):
        result = np.array(physical, dtype=np.float32, copy=True)
        valid = np.asarray(valid, bool)
        if (
            result.shape != valid.shape
            or result.shape[-1] != 20
            or not np.isfinite(result[valid]).all()
        ):
            raise ValueError(
                "EEF20 physical values/mask must align and valid labels must be finite"
            )
        scalars = result[..., NORMALIZED_DIMS]
        result[..., NORMALIZED_DIMS] = apply_scalar_scale_shift(
            scalars.reshape(-1, 8), self.scale_shift
        ).reshape(scalars.shape)
        return np.where(valid, result, 0).astype(np.float32)

    def denormalize(self, values, valid):
        result = np.array(values, dtype=np.float32, copy=True)
        scalars = result[..., NORMALIZED_DIMS]
        result[..., NORMALIZED_DIMS] = unapply_scalar_scale_shift(
            scalars.reshape(-1, 8), self.scale_shift
        ).reshape(scalars.shape)
        return np.where(valid, result, 0).astype(np.float32)


def encode_state(pose, normalizer):
    from pytorch3d.transforms import quaternion_to_matrix

    pose = torch.as_tensor(pose, dtype=torch.float32)
    rotation = quaternion_to_matrix(pose[..., 4:])
    values = (
        torch.cat(
            (pose[..., 1:4], rotation[..., :, 0], rotation[..., :, 1], pose[..., :1]),
            dim=-1,
        )
        .reshape(1, 20)
        .numpy()
    )
    mask = np.ones_like(values, dtype=bool)
    return {"state": normalizer.normalize(values, mask), "state_dim_mask": mask}
