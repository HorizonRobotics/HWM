# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Arm-only bounded IK with predicted hand/wrist joints held fixed."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class IKError(RuntimeError):
    """No command is returned for a chunk with an unsatisfied EEF target."""


class ArmIK:
    """Solve aligned hand-side wrist poses in URDF-root coordinates.

    The full FK chain includes predicted hand wrist angles, but optimization
    variables contain only arm joints. The observed arm pose seeds the first
    target; subsequent targets start at the previous solution. Limits come from
    the URDF, unless explicit live simulator limits are supplied. Fail explicitly
    rather than execute a distant/unreachable target.
    """

    def __init__(
        self,
        fk,
        spec,
        *,
        position_tolerance=0.001,
        rotation_tolerance=np.pi / 360,
        max_nfev=240,
        posture_weight=1e-4,
        max_restarts=12,
    ):
        self.fk, self.spec = fk, spec
        self.position_tolerance = position_tolerance
        self.rotation_tolerance = rotation_tolerance
        self.max_nfev = max_nfev
        self.posture_weight = posture_weight
        self.max_restarts = max_restarts
        self.last_diagnostics = []
        if (
            not np.isfinite([position_tolerance, rotation_tolerance, posture_weight]).all()
            or position_tolerance <= 0
            or rotation_tolerance <= 0
            or max_nfev < 1
            or posture_weight < 0
            or max_restarts < 0
        ):
            raise ValueError("IK tolerances and iteration budget must be positive")

    def solve(
        self,
        targets: np.ndarray,
        commands: np.ndarray,
        names: list[str],
        reference: np.ndarray,
        *,
        joint_position_limits: dict | None = None,
    ):
        """Return full [H,D] joints and [H,2,2] residuals (metres, radians)."""
        targets = np.asarray(targets, dtype=np.float64)
        out = np.array(commands, dtype=np.float64, copy=True)
        reference = np.asarray(reference, dtype=np.float64)
        if (
            out.ndim != 2
            or out.shape[1] != len(names)
            or targets.shape != (len(out), 2, 4, 4)
            or reference.shape != (len(names),)
            or len(set(names)) != len(names)
            or not all(np.isfinite(x).all() for x in (targets, out, reference))
        ):
            raise ValueError("Invalid IK targets, commands, names or measured seed")
        rotations = targets[..., :3, :3]
        if (
            not np.allclose(targets[..., 3, :], [0, 0, 0, 1])
            or not np.allclose(rotations.swapaxes(-1, -2) @ rotations, np.eye(3), atol=1e-5)
            or np.any(np.linalg.det(rotations) < 0)
        ):
            raise ValueError("IK targets must be rigid right-handed transforms")
        errors = np.zeros((len(out), 2, 2))
        self.last_diagnostics = []
        if joint_position_limits is not None:
            required = {n for side in self.spec["sides"].values() for n in side["arm_joint_names"]}
            if not required <= joint_position_limits.keys():
                raise ValueError("Live joint limits must cover all arm joints by name")
        for si, side in enumerate(("left", "right")):
            spec = self.spec["sides"][side]
            ids = [names.index(n) for n in spec["arm_joint_names"]]
            joints = [self.fk.joints[n.replace(".", "_")] for n in spec["arm_joint_names"]]
            if any(j["kind"] not in {"revolute", "continuous", "prismatic"} or j["mimic"] for j in joints):
                raise ValueError("IK variables must be independent movable arm joints")
            limits = (
                [j["limits"] for j in joints]
                if joint_position_limits is None
                else [joint_position_limits[n] for n in spec["arm_joint_names"]]
            )
            limits = np.asarray(limits, dtype=np.float64)
            if limits.shape != (len(ids), 2) or np.isnan(limits).any():
                raise ValueError("Joint limits must be named [lower, upper] pairs in radians/metres")
            lower, upper = limits.T.copy()
            if np.any(lower >= upper) or not np.isfinite(lower).all() or not np.isfinite(upper).all():
                # Continuous joints have no position limits; keep a local 2pi branch.
                for j, joint in enumerate(joints):
                    if joint["kind"] == "continuous":
                        lower[j], upper[j] = reference[ids[j]] - np.pi, reference[ids[j]] + np.pi
                if np.any(lower >= upper) or not np.isfinite(lower).all() or not np.isfinite(upper).all():
                    raise ValueError("Missing or invalid arm joint limits")
            seed = reference[ids]
            for t in range(len(out)):
                q = out[t].copy()
                target = targets[t, si]

                # A weak posture term resolves the 7-DoF nullspace near the measured/previous
                # pose; pose acceptance is still checked independently below.
                def residual(arm, q=q, ids=ids, spec=spec, target=target, seed=seed):
                    q[ids] = arm
                    pose = self.fk.pose(q[None], names, [spec["eef_link"]])[spec["eef_link"]][0]
                    rotation = pose[:3, :3] @ np.asarray(spec["eef_from_aligned"])
                    return np.r_[
                        pose[:3, 3] - target[:3, 3],
                        0.2 * Rotation.from_matrix(target[:3, :3].T @ rotation).as_rotvec(),
                        self.posture_weight * (arm - seed),
                    ]

                def optimize(start, residual=residual, lower=lower, upper=upper):
                    return least_squares(
                        residual,
                        np.clip(start, lower + 1e-9, upper - 1e-9),
                        bounds=(lower, upper),
                        max_nfev=self.max_nfev,
                        ftol=1e-10,
                        xtol=1e-10,
                        gtol=1e-10,
                    )

                def acceptable(candidate):
                    return (
                        np.linalg.norm(candidate.fun[:3]) <= self.position_tolerance
                        and np.linalg.norm(candidate.fun[3:6]) / 0.2 <= self.rotation_tolerance
                    )

                fit = optimize(seed)
                restarts = 0
                if not acceptable(fit):
                    # A bounded local minimum is not evidence of an unreachable
                    # wrist pose. Try alternate arm postures with fixed hands
                    # and limits; prefer a feasible solution near the seed.
                    rng = np.random.default_rng(0)
                    candidates = []
                    for attempt in range(self.max_restarts):
                        start = (
                            (lower + upper) / 2
                            if attempt == 0
                            else seed + rng.normal(size=len(seed)) * (0.35, 0.7, 1.4)[(attempt - 1) % 3]
                        )
                        candidate = optimize(start)
                        restarts += 1
                        if np.linalg.norm(candidate.fun[:6]) < np.linalg.norm(fit.fun[:6]):
                            fit = candidate
                        if acceptable(candidate):
                            candidates.append(candidate)
                            if len(candidates) >= 3:
                                break
                    if candidates:
                        fit = min(candidates, key=lambda candidate, seed=seed: np.linalg.norm(candidate.x - seed))
                r = residual(fit.x)
                errors[t, si] = np.linalg.norm(r[:3]), np.linalg.norm(r[3:6]) / 0.2
                if errors[t, si, 0] > self.position_tolerance or errors[t, si, 1] > self.rotation_tolerance:
                    raise IKError(
                        f"IK failed at frame {t}, {side}: "
                        f"{errors[t, si, 0]:.6f} m, {np.rad2deg(errors[t, si, 1]):.4f} deg; "
                        f"solver status={fit.status}, evaluations={fit.nfev}; no action chunk returned"
                    )
                out[t, ids] = fit.x
                self.last_diagnostics.append(
                    dict(frame=t, side=side, restarts=restarts, max_joint_change=float(np.max(np.abs(fit.x - seed))))
                )
                seed = fit.x
        return out, errors
