# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, 1.0 (the "License");

from __future__ import annotations

import torch


class FlowScheduler:
    """Continuous-time Flow-Matching scheduler with shift-based sampling."""

    def __init__(self, time_scale: int = 1000, shift: float = 5.0, eps: float = 1e-10):
        if time_scale <= 0:
            raise ValueError(f"`time_scale` must be positive, got {time_scale}")
        if shift <= 0:
            raise ValueError(f"`shift` must be positive, got {shift}")
        self.time_scale = int(time_scale)
        self.shift = float(shift)
        self.eps = float(eps)

    @staticmethod
    def _phi(u: torch.Tensor, shift: float) -> torch.Tensor:
        return shift * u / (1.0 + (shift - 1.0) * u)

    def build_inference_schedule(
        self,
        num_inference_steps: int,
        device: torch.device,
        dtype: torch.dtype,
        shift_override: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if num_inference_steps <= 0:
            raise ValueError(
                f"`num_inference_steps` must be positive, got {num_inference_steps}"
            )
        shift = self.shift if shift_override is None else float(shift_override)
        if shift <= 0:
            raise ValueError(f"`shift` must be positive, got {shift}")

        u_steps = torch.linspace(
            1.0, 0.0, num_inference_steps + 1, device=device, dtype=torch.float32
        )
        sigma_steps = self._phi(u_steps, shift)
        timesteps = sigma_steps[:-1] * float(self.time_scale)
        deltas = sigma_steps[1:] - sigma_steps[:-1]
        return timesteps.to(dtype=dtype), deltas.to(dtype=dtype)

    @staticmethod
    def step(
        model_output: torch.Tensor, delta: torch.Tensor, sample: torch.Tensor
    ) -> torch.Tensor:
        delta = delta.to(sample.device, dtype=sample.dtype)
        if delta.ndim == 0:
            return sample + model_output * delta
        delta = delta.view(-1, *([1] * (sample.ndim - 1)))
        return sample + model_output * delta
