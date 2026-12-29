# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Video and action branches of the HWM-0 diffusion transformer."""

from typing import TypedDict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .blocks import ActionCondition, DiTBlock, VideoCondition, VideoOutputHead, precompute_freqs_cis, sinusoidal_embedding_1d
from .history_packing import MOSAIC_GRID, HistoryLatents, HistoryPacking


class DiTConfig(TypedDict):
    """Architecture settings shared by the video and action branches."""

    text_dim: int
    freq_dim: int
    eps: float
    patch_size: list[int]
    num_heads: int
    num_layers: int


class ActionInputs(TypedDict):
    """Observed state [B,1,S] and valid channels for state and actions [B,L,D]."""

    state: Tensor
    state_mask: Tensor
    action_mask: Tensor


class DiT(nn.Module):
    def __init__(self, common: DiTConfig, dim: int, ffn_dim: int, attn_hidden_dim: int | None = None):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.text_dim = common["text_dim"]
        self.freq_dim = common["freq_dim"]
        self.eps = common["eps"]
        self.patch_size = common["patch_size"]
        self.attn_hidden_dim = dim if attn_hidden_dim is None else attn_hidden_dim
        self.num_heads = common["num_heads"]
        self.num_layers = common["num_layers"]

    def _init_embeddings(self):
        self.text_embedding = nn.Sequential(nn.Linear(self.text_dim, self.dim), nn.SiLU(), nn.Linear(self.dim, self.dim))
        self.time_embedding = nn.Sequential(nn.Linear(self.freq_dim, self.dim), nn.SiLU(), nn.Linear(self.dim, self.dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(self.dim, self.dim * 6))

    def _init_blocks(self, *, video=False, explicit_gating=False):
        self.blocks = nn.ModuleList(
            DiTBlock(
                self.dim, self.attn_hidden_dim, self.num_heads, self.ffn_dim, self.eps,
                gated=video and i % 4 == 3, gated_index=i // 4, explicit_gating=explicit_gating,
            )
            for i in range(self.num_layers)
        )

    @property
    def head_dim(self):
        return self.attn_hidden_dim // self.num_heads

    def embed_context(self, context, context_mask):
        if context_mask is None:
            context_mask = torch.ones(context.shape[:2], device=context.device, dtype=torch.bool)
        return self.text_embedding(context), context_mask[:, None, None, :]

    def embed_timestep(self, timestep):
        with torch.amp.autocast("cuda", dtype=torch.float32):
            embedding = sinusoidal_embedding_1d(self.freq_dim, timestep.flatten())
            t = self.time_embedding(embedding).view(*timestep.shape, self.dim)
            return t, self.time_projection(t).unflatten(-1, (6, self.dim))


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    assert dim % 2 == 0
    spatial_width = 2 * (dim // 6)
    widths = (dim - 2 * spatial_width, spatial_width, spatial_width)
    return tuple(precompute_freqs_cis(width, end, theta) for width in widths)


class VideoDiT(DiT):
    def __init__(
        self, in_dim: int, out_dim: int, *, common: DiTConfig, dim: int, ffn_dim: int,
        action_hz: float, explicit_gating: bool = False, attn_hidden_dim: int | None = None,
    ):
        super().__init__(common, dim, ffn_dim, attn_hidden_dim)
        self.action_clock_hz = action_hz
        self.patch_embedding = nn.Conv3d(in_dim, self.dim, kernel_size=self.patch_size, stride=self.patch_size)
        self._init_embeddings()
        self._init_blocks(video=True, explicit_gating=explicit_gating)
        self.freqs = precompute_freqs_cis_3d(self.dim // self.num_heads)
        self.head = VideoOutputHead(self.dim, out_dim, self.patch_size, self.eps)
        self.history_packing = HistoryPacking(
            in_dim, self.dim, self.head_dim, rope_axis_dims=tuple(axis.shape[-1] * 2 for axis in self.freqs),
        )

    def unpatchify(self, x, grid_size):
        patches = x.reshape(x.size(0), *grid_size, *self.patch_size, -1)
        volume = patches.permute(0, 7, 1, 4, 2, 5, 3, 6)
        shape = [cells * size for cells, size in zip(grid_size, self.patch_size, strict=True)]
        return volume.reshape(x.size(0), volume.size(1), *shape)

    def prepare_conditioning(
        self, inputs: Tensor, context: Tensor, context_mask: Tensor | None, frame_pad: Tensor | None,
        history_context: HistoryLatents, latent_timestamps: Tensor,
    ) -> VideoCondition:
        """Prefix history tokens and cache both 3D video RoPE and action-clock key rotations."""
        b, _, t, h, w = inputs.shape
        if t % self.patch_size[0] or h % self.patch_size[1] or w % self.patch_size[2]:
            raise ValueError("Video latent dimensions must be divisible by the DiT patch size")
        if (
            t > len(self.freqs[0])
            or h // self.patch_size[1] > len(self.freqs[1])
            or w // self.patch_size[2] > len(self.freqs[2])
        ):
            raise ValueError("Video exceeds hwm0 RoPE capacity")
        f, h, w = (size // patch for size, patch in zip(inputs.shape[2:], self.patch_size, strict=True))
        if frame_pad is None:
            valid_mask = torch.ones((b, f * h * w), device=inputs.device, dtype=torch.bool)
        else:
            valid_mask = (~frame_pad).repeat_interleave(h * w, dim=1)
        if (h, w) != MOSAIC_GRID or history_context is None:
            raise ValueError(f"HWM-0 requires a {MOSAIC_GRID} mosaic grid and request-local history")
        if (
            latent_timestamps.shape != (inputs.shape[0], f)
            or not torch.is_floating_point(latent_timestamps)
            or not torch.isfinite(latent_timestamps).all()
            or (latent_timestamps[:, 1:] < latent_timestamps[:, :-1]).any()
        ):
            raise ValueError("latent_timestamps must be finite, nondecreasing floating point [B,T] seconds")
        seconds = (latent_timestamps - latent_timestamps[:, :1]).to(device=inputs.device, dtype=torch.float32)
        inverse_freqs = self.freqs[0][1].angle().to(inputs.device)
        phases = seconds[:, :, None] * inverse_freqs
        temporal = torch.polar(torch.ones_like(phases), phases).repeat_interleave(h * w, dim=1).unsqueeze(2)
        rows = self.freqs[1][:h, None].expand(h, w, -1)
        cols = self.freqs[2][None, :w].expand(h, w, -1)
        spatial = torch.cat((rows, cols), -1).reshape(h * w, 1, -1).to(inputs.device)
        freqs = torch.cat((temporal, spatial.repeat(f, 1, 1).expand(b, -1, -1, -1)), dim=-1)
        history_tokens, history_freqs, history_valid = self.history_packing(history_context, inputs)
        history_length = history_tokens.shape[1]
        freqs = torch.cat((history_freqs, freqs), dim=1)
        valid_mask = torch.cat((history_valid, valid_mask), dim=1)
        positions = seconds * self.action_clock_hz
        omega = 1 / (
            10000 ** (torch.arange(0, self.head_dim, 2, device=inputs.device).float() / self.head_dim)
        )
        phase = positions[..., None] * omega
        cross_freqs = torch.polar(torch.ones_like(phase), phase).repeat_interleave(h * w, dim=1).unsqueeze(2)
        cross_freqs = F.pad(cross_freqs, (0, 0, 0, 0, history_length, 0), value=1)
        return VideoCondition(
            *self.embed_context(context, context_mask), valid_mask, freqs, inputs.shape, inputs.dtype,
            grid_size=(f, h, w), history_tokens=history_tokens, cross_freqs=cross_freqs,
        )

    def prepare_step(
        self, inputs: Tensor, timestep: Tensor, conditioning: VideoCondition
    ) -> tuple[Tensor, Tensor, Tensor]:
        conditioning.validate_input(inputs)
        if timestep.shape != (len(inputs),):
            raise ValueError(f"Video timestep must have shape [{len(inputs)}], got {tuple(timestep.shape)}")
        frames, h, w = conditioning.grid_size
        # History and the observed frame are clean; only future frames carry noise.
        prefix = conditioning.history_length + h * w
        timestep = F.pad(timestep[:, None].expand(-1, (frames - 1) * h * w), (prefix, 0))
        time_embedding, time_modulation = self.embed_timestep(timestep)
        tokens = self.patch_embedding(inputs).flatten(2).transpose(1, 2).contiguous()
        tokens = torch.cat((conditioning.history_tokens, tokens), dim=1)
        return tokens, time_embedding.to(inputs.dtype), time_modulation.to(inputs.dtype)

    def finalize(self, tokens: Tensor, time_embedding: Tensor, conditioning: VideoCondition) -> Tensor:
        start = conditioning.history_length
        return self.unpatchify(self.head(tokens[:, start:], time_embedding[:, start:]), conditioning.grid_size)


class ActionDiT(DiT):
    def __init__(
        self, action_dim: int, *, common: DiTConfig, dim: int, ffn_dim: int,
        attn_hidden_dim: int | None = None, specified_action_dim: int = 0,
        specified_state_dim: int | None = None, mask_specified_action_input: bool = True,
    ):
        super().__init__(common, dim, ffn_dim, attn_hidden_dim)
        self.specified_action_dim = specified_action_dim
        self.specified_state_dim = specified_action_dim if specified_state_dim is None else specified_state_dim
        if self.specified_state_dim and not specified_action_dim:
            raise ValueError("Extra state channels require an extra action head")
        self.mask_specified_action_input = mask_specified_action_input
        self._init_embeddings()
        self.action_encoder = nn.Linear(action_dim, self.dim)
        self._init_blocks()
        self.freqs = precompute_freqs_cis(self.head_dim)
        self.head = nn.Linear(self.dim, action_dim)
        if specified_action_dim:
            self.specified_encoder = nn.Linear(specified_action_dim, self.dim, bias=False)
            nn.init.zeros_(self.specified_encoder.weight)
            self.specified_head = nn.Linear(self.dim, specified_action_dim)
            if self.specified_state_dim not in (0, specified_action_dim):
                self.specified_state_encoder = nn.Linear(self.specified_state_dim, self.dim, bias=False)
                nn.init.zeros_(self.specified_state_encoder.weight)

    def prepare_conditioning(
        self, inputs: Tensor, context: Tensor, context_mask: Tensor | None, action_inputs: ActionInputs,
    ) -> ActionCondition:
        """Prepend the observed state to the action sequence for attention and RoPE."""
        seq_len = inputs.shape[1] + 1
        if seq_len > self.freqs.shape[0]:
            raise ValueError("Action token length exceeds RoPE cache")
        state = action_inputs["state"]
        state_mask = action_inputs["state_mask"]
        action_mask = action_inputs["action_mask"]
        if (
            state.shape != (inputs.shape[0], 1, self.action_encoder.in_features + self.specified_state_dim)
            or state_mask.shape != state.shape
            or action_mask.shape != inputs.shape
        ):
            raise ValueError("State-prefix condition shapes do not match actions")
        valid = torch.cat((state_mask.any(-1), action_mask.any(-1)), 1)
        freqs = self.freqs[:seq_len].view(seq_len, 1, -1).to(inputs.device)
        return ActionCondition(
            *self.embed_context(context, context_mask), valid, freqs, inputs.shape, inputs.dtype,
            observed_state=torch.where(state_mask, state, 0),
            specified_action_mask=action_mask[..., -self.specified_action_dim:] if self.specified_action_dim else None,
        )

    def prepare_step(self, inputs: Tensor, timestep: Tensor, conditioning: ActionCondition) -> tuple[Tensor, Tensor]:
        conditioning.validate_input(inputs)
        observed = conditioning.observed_state
        timestep = F.pad(timestep[:, None].expand(-1, inputs.shape[1]), (1, 0))
        _, time_modulation = self.embed_timestep(timestep)
        if self.specified_action_dim:
            inputs, extra = inputs.split((self.action_encoder.in_features, self.specified_action_dim), dim=-1)
            if self.mask_specified_action_input:
                extra = torch.where(conditioning.specified_action_mask, extra, 0)
            observed, state_extra = observed.split((self.action_encoder.in_features, self.specified_state_dim), dim=-1)
        tokens = self.action_encoder(torch.cat((observed, inputs), 1))
        if self.specified_action_dim:
            if not self.specified_state_dim:
                residual = F.pad(self.specified_encoder(extra), (0, 0, 1, 0))
            elif self.specified_state_dim != self.specified_action_dim:
                residual = torch.cat((self.specified_state_encoder(state_extra), self.specified_encoder(extra)), 1)
            else:
                residual = self.specified_encoder(torch.cat((state_extra, extra), 1))
            tokens = tokens + residual
        return tokens, time_modulation.to(inputs.dtype)

    def finalize(self, tokens: Tensor) -> Tensor:
        tokens = tokens[:, 1:]
        eef = self.head(tokens)
        return torch.cat((eef, self.specified_head(tokens)), -1) if self.specified_action_dim else eef
