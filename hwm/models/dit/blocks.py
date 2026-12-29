# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0 AND MIT
#
# GatedDeltaNet.forward adapted from Flash Linear Attention (MIT):
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# DiT reference: FastWAM (MIT). See NOTICE.md.
# Copyright (c) 2026 The FastWAM Authors

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from diffusers.models.embeddings import apply_rotary_emb, get_1d_rotary_pos_embed

from .attention import AttentionProjections, CrossAttention, JointAttention


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    half = dim // 2
    exponent = torch.arange(half, device=position.device, dtype=torch.float64) / -half
    phase = position.double()[:, None] * (10000.0 ** exponent)
    return torch.cat((phase.cos(), phase.sin()), dim=-1).to(position.dtype)


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0) -> torch.Tensor:
    return get_1d_rotary_pos_embed(dim, end, theta=theta)


def rope_apply(x: torch.Tensor, freqs: torch.Tensor, num_heads: int) -> torch.Tensor:
    phases = freqs.squeeze(-2)
    if phases.ndim == 2:
        phases = phases.unsqueeze(0)
    heads = x.unflatten(-1, (num_heads, -1))
    return apply_rotary_emb(heads, phases, use_real=False).flatten(2)


class VideoOutputHead(nn.Module):
    def __init__(self, dim, out_dim, patch_size, eps):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.head = nn.Linear(dim, math.prod(patch_size) * out_dim)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / math.sqrt(dim))

    def forward(self, tokens: Tensor, time_embedding: Tensor) -> Tensor:
        shift, scale = (self.modulation.to(time_embedding) + time_embedding.unsqueeze(2)).unbind(2)
        return self.head(modulate(self.norm(tokens), shift, scale))


@dataclass(frozen=True)
class BranchCondition:
    context: torch.Tensor
    context_mask: torch.Tensor
    valid_mask: torch.Tensor
    freqs: torch.Tensor
    input_shape: torch.Size
    dtype: torch.dtype

    def validate_input(self, inputs):
        if inputs.shape != self.input_shape or inputs.device != self.valid_mask.device or inputs.dtype != self.dtype:
            raise ValueError("Input shape, device and dtype must match the prepared condition")


@dataclass(frozen=True)
class VideoCondition(BranchCondition):
    grid_size: tuple[int, int, int]
    history_tokens: torch.Tensor
    cross_freqs: torch.Tensor

    @property
    def history_length(self):
        return self.history_tokens.shape[1]


@dataclass(frozen=True)
class ActionCondition(BranchCondition):
    observed_state: torch.Tensor
    specified_action_mask: torch.Tensor | None


class DiTBlock(nn.Module):
    def __init__(self, dim, attn_hidden_dim, num_heads, ffn_dim, eps, gated, gated_index, explicit_gating):
        super().__init__()
        if num_heads <= 0 or attn_hidden_dim % num_heads:
            raise ValueError("hwm0 attention width must be divisible by a positive head count")
        self.num_heads = num_heads
        self.explicit_gating = explicit_gating
        self.use_gated_attention = gated
        if self.use_gated_attention:
            from fla.layers import GatedDeltaNet

            self.gated_delta = GatedDeltaNet(hidden_size=dim, num_heads=num_heads, norm_eps=eps, layer_idx=gated_index)
        else:
            self.self_attn = AttentionProjections(dim, attn_hidden_dim // num_heads, num_heads, eps)
        self.cross_attn = CrossAttention(dim, attn_hidden_dim // num_heads, num_heads, eps)
        self.self_attn_norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.cross_attn_norm = nn.LayerNorm(dim, eps=eps)
        self.ffn_norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.SiLU(), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def _gated_forward(self, x):
        block = self.gated_delta
        if not self.training and not self.explicit_gating:
            return block(x)[0]

        # Adapted from FLA's GatedDeltaNet.forward (MIT; see NOTICE.md).
        # The reference kernel rounds each projection to BF16 before the FP32 gate.
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        q = block.q_conv1d(block.q_proj(x))[0].unflatten(-1, (-1, block.head_k_dim))
        k = block.k_conv1d(block.k_proj(x))[0].unflatten(-1, (-1, block.head_k_dim))
        v = block.v_conv1d(block.v_proj(x))[0].unflatten(-1, (-1, block.head_v_dim))
        beta = block.b_proj(x).sigmoid()
        g = -block.A_log.float().exp() * F.softplus(block.a_proj(x).float() + block.dt_bias)
        y, _ = chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
        gate = block.g_proj(x).unflatten(-1, (-1, block.head_v_dim))
        return block.o_proj(block.o_norm(y, gate).flatten(2))

    def _attention(self, inputs, condition, attention, video_kv):
        if self.use_gated_attention:
            # Gated layers process history separately and supply no K/V to actions.
            split = condition.history_length
            if not split:
                return self._gated_forward(inputs), None
            past = self._gated_forward(inputs[:, :split])
            current = self._gated_forward(inputs[:, split:])
            return torch.cat((past, current), dim=1), None

        def heads(x):
            return x.unflatten(-1, (self.num_heads, -1)).transpose(1, 2)

        q, k, v = self.self_attn.project_qkv(inputs)
        q = heads(rope_apply(q, condition.freqs, self.num_heads))
        v = heads(v)
        local_k = heads(rope_apply(k, condition.freqs, self.num_heads))
        if isinstance(condition, VideoCondition):
            # Video self-attention uses 3D positions; action queries use the action clock.
            cross_k = heads(rope_apply(k, condition.cross_freqs, self.num_heads))
            output = attention.video(q, local_k, v)
            video_kv = cross_k, v
        else:
            output = attention.action(q, local_k, v, video_kv)
            video_kv = None
        return self.self_attn.o(output.transpose(1, 2).flatten(2)), video_kv

    def forward(
        self,
        tokens: Tensor,
        condition: VideoCondition | ActionCondition,
        time_modulation: Tensor,
        attention: JointAttention,
        *,
        video_kv: tuple[Tensor, Tensor] | None = None,
        planner: tuple[CrossAttention, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        """Update [B,N,D] tokens. Only full-attention video blocks export K/V to actions."""
        modulation = self.modulation.to(time_modulation) + time_modulation
        scale_msa, shift_msa, gate_msa, scale_mlp, shift_mlp, gate_mlp = modulation.unbind(2)
        inputs = modulate(self.self_attn_norm(tokens), shift_msa, scale_msa)
        output, kv = self._attention(inputs, condition, attention, video_kv)
        x = tokens + gate_msa * output
        x = x + self.cross_attn(self.cross_attn_norm(x), condition.context, context_mask=condition.context_mask)
        if planner is not None:
            if not isinstance(condition, VideoCondition):
                raise ValueError("Only video blocks accept planner tokens")
            cross_attn, planner_tokens = planner
            # Only the current and future video tokens read the planner.
            start = condition.history_length
            video = x[:, start:]
            delta = cross_attn(F.layer_norm(video, (video.size(-1),)), planner_tokens.to(video))
            x = x + F.pad(delta, (0, 0, start, 0))
        ffn_input = modulate(self.ffn_norm(x), shift_mlp, scale_mlp)
        return x + gate_mlp * self.ffn(ffn_input), kv
