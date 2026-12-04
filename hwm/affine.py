from __future__ import annotations

import numpy as np


def validate_joint_scale_shift(joint_scale_shift: np.ndarray) -> None:
    """Validate ``[num_slots, 2]`` scale/shift parameters."""

    if joint_scale_shift.ndim != 2 or joint_scale_shift.shape[1] != 2:
        raise ValueError(
            f"Expected `joint_scale_shift` shape [num_slots, 2], got {joint_scale_shift.shape}."
        )


def apply_scalar_scale_shift(
    actions: np.ndarray,
    joint_scale_shift: np.ndarray,
) -> np.ndarray:
    """Normalize flat scalar actions, such as absolute qpos, per dimension."""

    actions = _validate_actions(actions)
    joint_scale_shift = _as_scale_shift(joint_scale_shift, actions.dtype)
    if actions.shape[-1] != joint_scale_shift.shape[0]:
        raise ValueError(
            f"Scalar action_dim={actions.shape[-1]} does not match joint_scale_shift slots={joint_scale_shift.shape[0]}."
        )
    scale = joint_scale_shift[:, 0]
    shift = joint_scale_shift[:, 1]
    return (actions - shift) / scale


def unapply_scalar_scale_shift(
    normalized_actions: np.ndarray,
    joint_scale_shift: np.ndarray,
) -> np.ndarray:
    """Invert :func:`apply_scalar_scale_shift`."""

    actions = _validate_actions(normalized_actions)
    joint_scale_shift = _as_scale_shift(joint_scale_shift, actions.dtype)
    if actions.shape[-1] != joint_scale_shift.shape[0]:
        raise ValueError(
            f"Scalar action_dim={actions.shape[-1]} does not match joint_scale_shift slots={joint_scale_shift.shape[0]}."
        )
    scale = joint_scale_shift[:, 0]
    shift = joint_scale_shift[:, 1]
    return actions * scale + shift


def _validate_actions(actions: np.ndarray) -> np.ndarray:
    actions = np.asarray(actions)
    if actions.ndim < 2:
        raise ValueError(
            f"Expected actions with shape [..., T, D] or [T, D], got {actions.shape}."
        )
    return actions


def _as_scale_shift(
    joint_scale_shift: np.ndarray,
    dtype: np.dtype,
) -> np.ndarray:
    value = np.asarray(joint_scale_shift, dtype=dtype)
    validate_joint_scale_shift(value)
    if np.any(value[:, 0] == 0):
        raise ValueError("joint_scale_shift contains a zero scale value.")
    return value
