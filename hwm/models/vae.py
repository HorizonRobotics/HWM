# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wan latent encoding for the first frame, training videos and observation history."""

import numpy as np
import torch
from diffusers import AutoencoderKLWan

from hwm.utils.processing.image import HEAD_SIZE, check_history_images

from .dit.history_packing import HistoryLatents


class WanEncoder(torch.nn.Module):
    def __init__(self, vae, interface):
        super().__init__()
        self.history_hz = interface.get("history", {}).get("source_fps", interface["action_hz"])
        self.vae = AutoencoderKLWan.from_pretrained(str(vae), torch_dtype=torch.bfloat16, local_files_only=True)
        self.register_buffer("mean", torch.tensor(self.vae.config.latents_mean).reshape(1, -1, 1, 1, 1))
        self.register_buffer("inv_std", 1 / torch.tensor(self.vae.config.latents_std).reshape(1, -1, 1, 1, 1))

    def encode(self, x):
        latent = self.vae.encode(x).latent_dist.mode()
        return ((latent.float() - self.mean.float()) * self.inv_std.float()).to(latent.dtype)

    def encode_history(self, examples, mosaics):
        """Encode past camera frames with the current frame, grouped by padded length."""
        device = self.mean.device
        latents, times = [None] * len(examples), [None] * len(examples)
        buckets = {}
        for i, (x, current) in enumerate(zip(examples, mosaics, strict=True)):
            past = list(x["memory_images"])
            seconds = x["memory_times"]
            if len(seconds) != len(past) or any(t >= 0 for t in seconds):
                raise ValueError("Expected one negative timestamp per historical frame")
            # Round through camera ticks before FP32 division to preserve history RoPE.
            offsets = [t * self.history_hz for t in seconds]
            if not past:
                continue
            check_history_images(past)
            pad = -len(past) % 4
            frames = [past[0]] * pad + past + [current[:HEAD_SIZE[0]]]
            ticks = [offsets[0]] * pad + offsets + [0]
            buckets.setdefault(len(frames), []).append((i, frames, [ticks[0], *ticks[4::4]]))
        for rows in buckets.values():
            indices, frames, ticks = zip(*rows)
            batch = torch.from_numpy(np.stack(frames)).to(device=device, dtype=torch.bfloat16)
            enc = self.encode(batch.permute(0, 4, 1, 2, 3).div(127.5).sub(1))
            ts = torch.tensor(ticks, device=device, dtype=torch.float32) / self.history_hz
            for i, z, t in zip(indices, enc, ts, strict=True):
                latents[i], times[i] = z, t
        return HistoryLatents(latents, times)
