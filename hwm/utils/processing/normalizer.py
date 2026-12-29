# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Affine normalization for state and action channels."""

import numpy as np


def vector(values, size):
    result = np.asarray(values, dtype=np.float32)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"Expected {size} finite values, got {result.shape}")
    return result


class Normalizer:
    def __init__(self, config):
        size = config["size"]
        self.center = np.zeros(size, dtype=np.float32)
        self.scale = np.ones(size, dtype=np.float32)
        self.low = np.full(size, -np.inf, dtype=np.float32)
        self.high = np.full(size, np.inf, dtype=np.float32)
        for indices, center, scale, low, high in self.validate(config):
            self.center[indices] = center
            self.scale[indices] = scale
            self.low[indices], self.high[indices] = low, high

    @staticmethod
    def validate(config):
        """Check sparse groups without allocating full-width channel arrays."""
        size = config["size"]
        groups = []
        used = set()
        for group in config.get("affine", ()):
            indices = group["indices"]
            if (not indices or any(type(i) is not int or not 0 <= i < size for i in indices)
                    or len(set(indices)) != len(indices) or used.intersection(indices)):
                raise ValueError("Invalid or overlapping affine indices")
            used.update(indices)
            center = vector(group["center"], len(indices))
            scale = vector(group["scale"], len(indices))
            if np.any(scale <= 0):
                raise ValueError("Affine scales must be positive")
            low, high = -np.inf, np.inf
            if "clip" in group:
                low, high = vector(group["clip"], 2)
                if low > high:
                    raise ValueError("Invalid affine clipping bounds")
            groups.append((indices, center, scale, low, high))
        return groups

    def normalize(self, values):
        return np.clip((values - self.center) / self.scale, self.low, self.high)

    def denormalize(self, values):
        return values * self.scale + self.center

    def normalize_labels(self, values, rows, active=True):
        """Normalize valid entries; accept either a channel mask or a per-step mask."""
        shape = (rows, len(self.center))
        mask = np.broadcast_to(active, shape)
        if values.shape != shape or not np.isfinite(values[mask]).all():
            raise ValueError(f"Expected finite labels with shape {shape} on active channels")
        return np.where(mask, self.normalize(values), 0).astype(np.float32), mask
