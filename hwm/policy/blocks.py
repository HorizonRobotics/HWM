from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F
from diffusers.models.embeddings import apply_rotary_emb, get_1d_rotary_pos_embed


def scaled_dot_product_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, ctx_mask: torch.Tensor | None = None
) -> torch.Tensor:
    if q.ndim == 4:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=ctx_mask)

    def split_heads(tensor):
        return tensor.unflatten(-1, (num_heads, -1)).transpose(1, 2)

    if ctx_mask is not None and ctx_mask.ndim == 3:
        ctx_mask = ctx_mask[:, None]
    attended = F.scaled_dot_product_attention(split_heads(q), split_heads(k), split_heads(v), attn_mask=ctx_mask)
    return attended.transpose(1, 2).flatten(2)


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


class RMSNorm(nn.RMSNorm):
    def __init__(self, dim, eps=1e-5):
        super().__init__(dim, eps=eps)

    def forward(self, x):
        unit = F.rms_norm(x.float(), self.normalized_shape, eps=self.eps)
        return unit.to(x.dtype) * self.weight


class _AttentionProjections(nn.Module):
    def __init__(self, hidden_dim, attn_head_dim, num_heads, eps=1e-6):
        super().__init__()
        self.hidden_dim, self.attn_head_dim, self.num_heads = hidden_dim, attn_head_dim, num_heads
        width = self.attn_hidden_dim = num_heads * attn_head_dim
        self.q, self.k, self.v = (nn.Linear(hidden_dim, width) for _ in range(3))
        self.o = nn.Linear(width, hidden_dim)
        self.norm_q, self.norm_k = (RMSNorm(width, eps) for _ in range(2))

    def _project(self, tokens, context):
        return self.norm_q(self.q(tokens)), self.norm_k(self.k(context)), self.v(context)

    def _attend(self, q, k, v, mask):
        return self.o(scaled_dot_product_attention(q, k, v, self.num_heads, mask))


class SelfAttention(_AttentionProjections):
    def project_qkv(self, x, freqs):
        q, k, v = self._project(x, x)
        return rope_apply(q, freqs, self.num_heads), rope_apply(k, freqs, self.num_heads), v

    def forward(self, x, freqs, self_attn_mask=None):
        return self._attend(*self.project_qkv(x, freqs), self_attn_mask)


class CrossAttention(_AttentionProjections):
    def forward(self, x, ctx, ctx_mask=None):
        return self._attend(*self._project(x, ctx), ctx_mask)


class Head(nn.Module):
    def __init__(self, dim, out_dim, patch_size, eps):
        super().__init__()
        self.dim, self.patch_size = dim, patch_size
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.head = nn.Linear(dim, math.prod(patch_size) * out_dim)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / math.sqrt(dim))

    def forward(self, x, t_mod):
        if t_mod.ndim == 2:
            t_mod = t_mod[:, None, :]
        shift, scale = self.modulation.to(t_mod).unbind(1)
        return self.head(modulate(self.norm(x), shift + t_mod, scale + t_mod))
