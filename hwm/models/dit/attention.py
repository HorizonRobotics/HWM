# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
import torch
from torch import nn
from torch.nn import functional as F

from .history_packing import HEAD_GRID


class RMSNorm(nn.RMSNorm):
    def __init__(self, dim, eps=1e-5):
        super().__init__(dim, eps=eps)

    def forward(self, x):
        unit = F.rms_norm(x.float(), self.normalized_shape, eps=self.eps)
        return unit.to(x.dtype) * self.weight


class AttentionProjections(nn.Module):
    def __init__(self, hidden_dim, attn_head_dim, num_heads, eps=1e-6):
        super().__init__()
        self.attn_head_dim, self.num_heads = attn_head_dim, num_heads
        width = num_heads * attn_head_dim
        self.q, self.k, self.v = (nn.Linear(hidden_dim, width) for _ in range(3))
        self.o = nn.Linear(width, hidden_dim)
        self.norm_q, self.norm_k = (RMSNorm(width, eps) for _ in range(2))

    def project_qkv(self, tokens, context=None):
        if context is None:
            context = tokens
        return self.norm_q(self.q(tokens)), self.norm_k(self.k(context)), self.v(context)


class CrossAttention(AttentionProjections):
    def forward(
        self, tokens: torch.Tensor, context: torch.Tensor, context_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        q, k, v = (t.unflatten(-1, (self.num_heads, -1)).transpose(1, 2)
                   for t in self.project_qkv(tokens, context))
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=context_mask)
        return self.o(attended.transpose(1, 2).flatten(2))


@lru_cache(maxsize=32)
def _flash_available(device, dtype, head_dim):
    if device.type != "cuda" or dtype not in (torch.float16, torch.bfloat16) or head_dim > 256:
        return False
    if torch.cuda.get_device_capability(device)[0] < 8:
        return False
    try:
        from flash_attn import flash_attn_func, flash_attn_varlen_func
    except (ImportError, OSError) as exc:
        logging.getLogger(__name__).warning("Flash unavailable; using SDPA: %s", exc)
        return False
    return True


@dataclass
class AttentionLayout:
    query_valid: torch.Tensor
    backend: str = "sdpa"
    mask: torch.Tensor | None = None
    query_indices: torch.Tensor | None = None
    key_indices: torch.Tensor | None = None
    cu_query: torch.Tensor | None = None
    cu_key: torch.Tensor | None = None
    max_query: int = 0
    max_key: int = 0


def _layout(query_valid, key_valid, dtype, head_dim):
    layout = AttentionLayout(query_valid)
    device = key_valid.device
    if _flash_available(device, dtype, head_dim):
        if bool(key_valid.all()):
            layout.backend = "flash"
            return layout
        layout.backend = "varlen"
        q_lengths = query_valid.sum(-1, dtype=torch.int32)
        k_lengths = key_valid.sum(-1, dtype=torch.int32)
        active = (q_lengths > 0) & (k_lengths > 0)
        layout.query_indices = (query_valid & active[:, None]).flatten().nonzero().flatten()
        layout.key_indices = (key_valid & active[:, None]).flatten().nonzero().flatten()
        q_lengths, k_lengths = q_lengths[active], k_lengths[active]
        layout.cu_query = F.pad(q_lengths.cumsum(0, dtype=torch.int32), (1, 0))
        layout.cu_key = F.pad(k_lengths.cumsum(0, dtype=torch.int32), (1, 0))
        if q_lengths.numel():
            layout.max_query = int(q_lengths.max())
            layout.max_key = int(k_lengths.max())
        return layout
    layout.mask = key_valid[:, None, None, :]
    return layout


def attention(q, k, v, layout):
    if layout.backend == "flash":
        from flash_attn import flash_attn_func

        result = flash_attn_func(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            deterministic=torch.are_deterministic_algorithms_enabled(),
        )
        return result.transpose(1, 2) * layout.query_valid[:, None, :, None]
    if layout.backend == "varlen":
        from flash_attn import flash_attn_varlen_func

        if layout.max_query == 0:
            return q * 0 + k[:, :, :0].sum() + v[:, :, :0].sum()
        queries = q.transpose(1, 2)
        packed = flash_attn_varlen_func(
            queries.flatten(0, 1).index_select(0, layout.query_indices),
            k.transpose(1, 2).flatten(0, 1).index_select(0, layout.key_indices),
            v.transpose(1, 2).flatten(0, 1).index_select(0, layout.key_indices),
            layout.cu_query,
            layout.cu_key,
            layout.max_query,
            layout.max_key,
            deterministic=torch.are_deterministic_algorithms_enabled(),
            dropout_p=0.0,
            causal=False,
        )
        return (
            torch.zeros_like(queries)
            .flatten(0, 1)
            .index_copy(0, layout.query_indices, packed)
            .view_as(queries)
            .transpose(1, 2)
        )
    result = F.scaled_dot_product_attention(q, k, v, attn_mask=layout.mask)
    return result * layout.query_valid[:, None, :, None]


class JointAttention:
    """Request-local masks and packed indices, shared across layers and flow steps."""

    def __init__(self, video, action, video_cond, action_cond):
        self.history_length = video_cond.history_length
        self.video_valid = video_cond.valid_mask
        valid = action_cond.valid_mask
        video_dtype = self._attention_dtype(video, video_cond.dtype)
        action_dtype = self._attention_dtype(action, action_cond.dtype)
        if self.history_length:
            self.history_mask = self._history_mask(video_cond.grid_size)
        else:
            self.video_layout = _layout(self.video_valid, self.video_valid, video_dtype, video.head_dim)
        self.action_layout = _layout(valid, valid, action_dtype, action.head_dim)
        joint_valid = torch.cat((self.video_valid[:, self.history_length:], valid), dim=1)
        self.joint_layout = _layout(
            valid, joint_valid, torch.promote_types(action_dtype, video_dtype), action.head_dim
        )

    @staticmethod
    def _attention_dtype(branch, dtype):
        for block in branch.blocks:
            if not block.use_gated_attention:
                dtype = torch.promote_types(dtype, block.self_attn.norm_q.weight.dtype)
                dtype = torch.promote_types(dtype, block.self_attn.norm_k.weight.dtype)
        return dtype

    def _history_mask(self, grid_size):
        # Only head queries read history; history reads only the current head.
        length = self.history_length
        valid = self.video_valid
        frames, h, w = grid_size
        index = torch.arange(frames * h * w, device=valid.device)
        head = valid[:, length:] & (index % (h * w) < HEAD_GRID[0] * w)
        mask = valid.new_ones((valid.shape[0], valid.shape[1], valid.shape[1]))
        mask[:, length:, :length] = head[:, :, None]
        mask[:, :length, length:] = (head & (index < h * w))[:, None, :]
        return (mask & valid[:, None, :])[:, None]

    def video(self, q, k, v):
        if not self.history_length:
            return attention(q, k, v, self.video_layout)
        output = F.scaled_dot_product_attention(q, k, v, attn_mask=self.history_mask)
        return output * self.video_valid[:, None, :, None]

    def action(self, q, k, v, video_kv):
        if video_kv is None:
            return attention(q, k, v, self.action_layout)
        video_k, video_v = video_kv
        start = self.history_length
        keys = torch.cat((video_k[:, :, start:], k), dim=2)
        values = torch.cat((video_v[:, :, start:], v), dim=2)
        return attention(q, keys, values, self.joint_layout)
