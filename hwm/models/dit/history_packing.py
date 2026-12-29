# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import torch
from torch import nn
from torch.nn import functional as F

from hwm.utils.processing.image import HEAD_SIZE, MOSAIC_SIZE

# Wan compresses each spatial axis by 16; HWM-0 patches 2x2 latents per token.
VAE_STRIDE = 16
HEAD_LATENT_SIZE = tuple(size // VAE_STRIDE for size in HEAD_SIZE)
HEAD_GRID = tuple(size // 2 for size in HEAD_LATENT_SIZE)
MOSAIC_GRID = tuple(size // (VAE_STRIDE * 2) for size in MOSAIC_SIZE)


@dataclass
class HistoryLatents:
    latents: list
    times: list


def pad_for_kernel(value, kernel):
    t, h, w = value.shape[-3:]
    kt, kh, kw = kernel
    if t % kt == h % kh == w % kw == 0:
        return value
    return F.pad(value, (0, -w % kw, 0, -h % kh, 0, -t % kt), mode="replicate")


def pool_frequencies(freqs, kernel):
    components = torch.view_as_real(freqs).flatten(-2).permute(0, 4, 1, 2, 3)
    components = F.avg_pool3d(pad_for_kernel(components, kernel), kernel, stride=kernel)
    components = components.permute(0, 2, 3, 4, 1).contiguous()
    return torch.view_as_complex(components.reshape(*components.shape[:-1], -1, 2)).flatten(1, 3)


@lru_cache(maxsize=8)
def _history_rope_constants(sizes, device):
    with torch.inference_mode(False), torch.no_grad():
        omega = [1 / (10000 ** (torch.arange(0, size, 2, device=device).float() / size)) for size in sizes]
        height, width = HEAD_GRID
        h = torch.arange(height, device=device).float()[:, None] * omega[1]
        w = torch.arange(width, device=device).float()[:, None] * omega[2]
        spatial = torch.cat((h[:, None].expand(*HEAD_GRID, -1), w[None].expand(*HEAD_GRID, -1)), -1)
        spatial = torch.polar(torch.ones_like(spatial), spatial)
    return omega[0], spatial


def _batched_history_frequencies(times: torch.Tensor, axis_dims) -> torch.Tensor:
    omega, spatial = _history_rope_constants(axis_dims, times.device)
    phase = times.float()[..., None] * omega
    temporal = torch.polar(torch.ones_like(phase), phase)
    return torch.cat(
        (temporal[:, :, None, None].expand(-1, -1, *HEAD_GRID, -1), spatial[None, None].expand(*times.shape, -1, -1, -1)), -1
    )


class HistoryPacking(nn.Module):
    def __init__(self, in_dim, hidden_dim, head_dim, *, rope_axis_dims):
        super().__init__()
        self.head_dim = head_dim
        self.rope_axis_dims = tuple(rope_axis_dims)
        if (
            len(self.rope_axis_dims) != 3
            or sum(self.rope_axis_dims) != head_dim
            or any(size <= 0 or size % 2 for size in self.rope_axis_dims)
        ):
            raise ValueError("History RoPE requires three positive even axis dimensions summing to head_dim")
        self.proj = nn.Conv3d(in_dim, hidden_dim, (1, 2, 2), stride=(1, 2, 2))
        self.proj_2x = nn.Conv3d(in_dim, hidden_dim, (2, 4, 4), stride=(2, 4, 4))
        self.proj_4x = nn.Conv3d(in_dim, hidden_dim, (4, 8, 8), stride=(4, 8, 8))

    def forward(
        self, history: HistoryLatents, reference: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pack per-sample [C,T,H,W] latents into padded tokens [B,N,D],
        aligned RoPE frequencies [B,N,1,head_dim/2] and a valid mask [B,N].
        """
        if len(history.latents) != reference.shape[0] or len(history.times) != reference.shape[0]:
            raise ValueError("History batch size must match video")
        batch = len(history.latents)
        token_rows, frequency_rows = ([[] for _ in range(batch)] for _ in range(2))
        buckets = {layer: [] for layer in (self.proj, self.proj_2x, self.proj_4x)}
        for row, (latent, times) in enumerate(zip(history.latents, history.times, strict=True)):
            if latent is not None:
                if latent.ndim != 4 or tuple(latent.shape[-2:]) != HEAD_LATENT_SIZE:
                    raise ValueError(f"Expected [C,T,H,W] head latents with spatial size {HEAD_LATENT_SIZE}")
                length = latent.shape[1]
                if not 1 <= length <= 6 or times.shape != (length,):
                    raise ValueError("History requires 1..6 latent frames with aligned times")
                latent = latent.to(reference)
                times = times.to(reference.device)
                groups = [(slice(0, 1), self.proj)]
                if length > 1:
                    groups.append((slice(length - 1, length), self.proj))
                near = max(1, length - 3)
                if length > 2:
                    groups.append((slice(near, length - 1), self.proj_2x))
                if near > 1:
                    groups.append((slice(1, near), self.proj_4x))
                for order, (selection, layer) in enumerate(groups):
                    value = latent[:, selection].unsqueeze(0)
                    position = times[selection]
                    kt = layer.kernel_size[0]
                    value = pad_for_kernel(value, (kt, 1, 1))
                    if position.shape[0] < kt:
                        position = torch.cat((position, position[-1:].expand(kt - position.shape[0])))
                    buckets[layer].append((row, order, value, position))
        for layer, entries in buckets.items():
            if not entries:
                continue
            values = torch.cat([entry[2] for entry in entries])
            positions = torch.stack([entry[3] for entry in entries])
            tokens = layer(pad_for_kernel(values, layer.kernel_size)).flatten(2).transpose(1, 2)
            kt, kh, kw = layer.kernel_size
            kernel = (kt, kh // 2, kw // 2)
            freqs = pool_frequencies(_batched_history_frequencies(positions, self.rope_axis_dims), kernel)
            for (row, order, _, _), token, freq in zip(entries, tokens.unbind(), freqs.unbind(), strict=True):
                token_rows[row].append((order, token))
                frequency_rows[row].append((order, freq))
        rows, rotations = [], []
        for tokens, freqs in zip(token_rows, frequency_rows, strict=True):
            rows.append(
                torch.cat([value for _, value in sorted(tokens)])
                if tokens
                else reference.new_empty((0, self.proj.out_channels))
            )
            rotations.append(
                torch.cat([value for _, value in sorted(freqs)])
                if freqs
                else torch.empty((0, self.head_dim // 2), device=reference.device, dtype=torch.complex64)
            )
        width = max(row.shape[0] for row in rows)
        packed = torch.stack([F.pad(row, (0, 0, 0, width - len(row))) for row in rows])
        if torch.is_grad_enabled():
            # Keep unused scales in the distributed backward graph, even for empty histories.
            packed = packed + sum(
                parameter.reshape(-1)[0] * 0
                for layer in (self.proj, self.proj_2x, self.proj_4x)
                for parameter in (layer.bias, layer.weight)
            )
        freqs = torch.stack([F.pad(row, (0, 0, 0, width - len(row))) for row in rotations]).unsqueeze(2)
        valid = (
            torch.arange(width, device=reference.device)[None]
            < torch.tensor([len(row) for row in rows], device=reference.device)[:, None]
        )
        return packed, freqs, valid
