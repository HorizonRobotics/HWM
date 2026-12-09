from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
import torch
from torch import nn
from torch.nn import functional as F
from .history import HistoryPacking
from .blocks import CrossAttention, Head, SelfAttention, modulate, precompute_freqs_cis, rope_apply, sinusoidal_embedding_1d
from .branches import MoTExpertConditioning, MoTExpertState, MoTLayerIO, MoTTokenLayout


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    assert dim % 2 == 0
    spatial_width = 2 * (dim // 6)
    widths = (dim - 2 * spatial_width, spatial_width, spatial_width)
    return tuple(precompute_freqs_cis(width, end, theta) for width in widths)


class _ChunkCache(list):
    def update(self, *, layer_idx, offset, **state):
        self[layer_idx] = state


class HWM0DiTBlock(nn.Module):
    def __init__(self, dim, attn_hidden_dim, num_heads, ffn_dim, eps, kind, gated_index, chunk_size):
        super().__init__()
        if num_heads <= 0 or attn_hidden_dim % num_heads:
            raise ValueError("hwm0 attention width must be divisible by a positive head count")
        self.num_heads = num_heads
        self.use_linear_attn = kind == "GATED"
        self.gated_delta_chunk_size = chunk_size
        self.use_seq_parallel = False
        self.use_tp_in_getaeddeltanet = False
        self.use_tp_in_self_attn = False
        if self.use_linear_attn:
            from fla.layers import GatedDeltaNet

            self.gated_delta = GatedDeltaNet(hidden_size=dim, num_heads=num_heads, norm_eps=eps, layer_idx=gated_index)
        else:
            self.self_attn = SelfAttention(dim, attn_hidden_dim // num_heads, num_heads, eps)
        self.cross_attn = CrossAttention(dim, attn_hidden_dim // num_heads, num_heads, eps)
        self.self_attn_norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.cross_attn_norm = nn.LayerNorm(dim, eps=eps)
        self.ffn_norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.SiLU(), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    @staticmethod
    def gate(x, gate, residual):
        return x + gate * residual

    def _gated_forward(self, inputs):
        if inputs.shape[1] <= self.gated_delta_chunk_size:
            return self.gated_delta(inputs)[0]

        cache = _ChunkCache([None] * (self.gated_delta.layer_idx + 1))
        outputs = [
            self.gated_delta(chunk, past_key_values=cache, use_cache=True)[0]
            for chunk in inputs.split(self.gated_delta_chunk_size, dim=1)
        ]
        return torch.cat(outputs, dim=1)

    def prepare_attention(self, tokens, t_mod, freqs, history_length=0, cross_freqs=None):
        has_seq = t_mod.ndim == 4
        scale_msa, shift_msa, gate_msa, scale_mlp, shift_mlp, gate_mlp = (self.modulation.to(t_mod) + t_mod).chunk(
            6, dim=2 if has_seq else 1
        )
        if has_seq:
            scale_msa, shift_msa, gate_msa, scale_mlp, shift_mlp, gate_mlp = (
                value.squeeze(2) for value in (scale_msa, shift_msa, gate_msa, scale_mlp, shift_mlp, gate_mlp)
            )
        inputs = modulate(self.self_attn_norm(tokens), shift_msa, scale_msa)
        payload = {"gate_msa": gate_msa, "shift_mlp": shift_mlp, "scale_mlp": scale_mlp, "gate_mlp": gate_mlp}
        if self.use_linear_attn:
            if history_length:
                gated = torch.cat(
                    (self._gated_forward(inputs[:, :history_length]), self._gated_forward(inputs[:, history_length:])),
                    dim=1,
                )
            else:
                gated = self._gated_forward(inputs)
            return None, None, None, payload, gated
        if cross_freqs is None:
            q, k, v = self.self_attn.project_qkv(inputs, freqs)
        else:
            q = self.self_attn.norm_q(self.self_attn.q(inputs))
            k = self.self_attn.norm_k(self.self_attn.k(inputs))
            payload["cross_k"] = rope_apply(k, cross_freqs, self.num_heads)
            q, k = rope_apply(q, freqs, self.num_heads), rope_apply(k, freqs, self.num_heads)
            v = self.self_attn.v(inputs)
        return q, k, v, payload, None

    def post_attention(self, residual, attention_output, payload, context, context_mask):
        if not self.use_linear_attn:
            attention_output = self.self_attn.o(attention_output)
        x = self.gate(residual, payload["gate_msa"], attention_output)
        mask = None if context_mask is None else context_mask[:, None, None, :]
        x = x + self.cross_attn(self.cross_attn_norm(x), context, ctx_mask=mask)
        ffn_input = modulate(self.ffn_norm(x), payload["shift_mlp"], payload["scale_mlp"])
        return self.gate(x, payload["gate_mlp"], self.ffn(ffn_input))


class HWM0DiT(nn.Module):
    def __init__(
        self,
        dim,
        ffn_dim,
        text_dim,
        freq_dim,
        eps,
        patch_size,
        num_heads,
        num_layers,
        layers_settings,
        dilated_lengths,
        window_size=3,
        seperated_timestep=True,
        attn_hidden_dim=None,
        gated_delta_chunk_size=10240,
    ):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.text_dim = text_dim
        self.freq_dim = freq_dim
        self.eps = eps
        self.patch_size = patch_size
        self.seperated_timestep = seperated_timestep
        self.attn_hidden_dim = dim if attn_hidden_dim is None else attn_hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.layers_settings = list(layers_settings)
        self.window_size = window_size
        self.dilated_length = max(dilated_lengths)
        self.gated_delta_chunk_size = gated_delta_chunk_size
        if len(layers_settings) != num_layers or len(dilated_lengths) != 1:
            raise ValueError("hwm0 requires one layer setting per layer and one dilation")

    def _init_embeddings(self):
        self.text_embedding = nn.Sequential(nn.Linear(self.text_dim, self.dim), nn.SiLU(), nn.Linear(self.dim, self.dim))
        self.time_embedding = nn.Sequential(nn.Linear(self.freq_dim, self.dim), nn.SiLU(), nn.Linear(self.dim, self.dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(self.dim, self.dim * 6))

    def _init_blocks(self):
        blocks, gated_index = [], 0
        for kind in self.layers_settings:
            if kind not in {"SWA", "DSWA", "FA", "GATED"}:
                raise ValueError(f"Invalid hwm0 layer: {kind}")
            blocks.append(
                HWM0DiTBlock(
                    self.dim,
                    self.attn_hidden_dim,
                    self.num_heads,
                    self.ffn_dim,
                    self.eps,
                    kind,
                    gated_index,
                    self.gated_delta_chunk_size,
                )
            )
            gated_index += kind == "GATED"
        self.blocks = nn.ModuleList(blocks)

    @property
    def mot_num_layers(self):
        return self.num_layers

    @property
    def mot_num_heads(self):
        return self.num_heads

    @property
    def mot_head_dim(self):
        return self.attn_hidden_dim // self.num_heads

    def _prepare_conditioning(self, inputs, context, context_mask, layout, **payload):
        if context_mask is None:
            context_mask = torch.ones(context.shape[:2], device=context.device, dtype=torch.bool)
        payload.update(context=self.text_embedding(context), context_mask=context_mask)
        return MoTExpertConditioning(layout, payload, tuple(inputs.shape), inputs.device, inputs.dtype)

    def _embed_step(self, inputs, timestep, conditioning):
        raise NotImplementedError

    def prepare_step(self, inputs, timestep, conditioning):
        conditioning.validate_input(inputs)
        tokens, payload = self._embed_step(inputs, timestep, conditioning)
        return MoTExpertState(tokens, conditioning.layout, {**conditioning.payload, **payload})

    def prepare(self, inputs, timestep, context, context_mask, valid_mask=None, frame_ids=None, **kwargs):
        return self.prepare_step(
            inputs, timestep, self.prepare_conditioning(inputs, context, context_mask, valid_mask, frame_ids, **kwargs)
        )

    def mot_layer_qkv(self, layer_idx, state):
        q, k, v, payload, gated = self.blocks[layer_idx].prepare_attention(
            state.tokens,
            state.payload["t_mod"],
            state.payload["freqs"],
            state.payload.get("history_length", 0),
            state.payload.get("cross_freqs"),
        )
        if gated is not None:
            return MoTLayerIO(None, None, None, state.tokens, payload, attention_output=gated)

        def heads(x):
            return x.reshape(x.shape[0], x.shape[1], self.num_heads, -1).transpose(1, 2)

        return MoTLayerIO(
            heads(q),
            heads(k),
            heads(v),
            state.tokens,
            payload,
            cross_k=heads(payload["cross_k"]) if "cross_k" in payload else None,
        )

    def mot_layer_post_attention(self, layer_idx, attention_output, layer_io, state):
        if layer_io.attention_output is None:
            attention_output = attention_output.transpose(1, 2).flatten(2)
        tokens = self.blocks[layer_idx].post_attention(
            layer_io.residual,
            attention_output,
            layer_io.payload,
            state.payload["context"],
            state.payload["context_mask"],
        )
        return MoTExpertState(tokens, state.layout, state.payload)


class HWM0VideoDiT(HWM0DiT):
    def __init__(self, in_dim, out_dim, enable_history_packing=False, **kwargs):
        super().__init__(**kwargs)
        self.in_dim = in_dim
        self.enable_history_packing = enable_history_packing
        self.action_dim = None
        self.patch_embedding = nn.Conv3d(in_dim, self.dim, kernel_size=self.patch_size, stride=self.patch_size)
        self._init_embeddings()
        self.proprio_encoder = self.action_encoder = None
        self._init_blocks()
        self.freqs = precompute_freqs_cis_3d(self.dim // self.num_heads)
        self.head = Head(self.dim, out_dim, self.patch_size, self.eps)
        if self.enable_history_packing:
            self.history_packing = HistoryPacking(
                in_dim,
                self.dim,
                self.mot_head_dim,
                rope_axis_dims=tuple(axis.shape[-1] * 2 for axis in self.freqs),
            )

    def patchify(self, x, control_camera_latents_input=None):
        grid = self.patch_embedding(x)
        return grid.flatten(2).transpose(1, 2).contiguous(), grid.shape[2:]

    def unpatchify(self, x, grid_size):
        patches = x.reshape(x.size(0), *grid_size, *self.patch_size, -1)
        volume = patches.permute(0, 7, 1, 4, 2, 5, 3, 6)
        shape = [cells * size for cells, size in zip(grid_size, self.patch_size, strict=True)]
        return volume.reshape(x.size(0), volume.size(1), *shape)

    def build_token_layout(self, inputs, frame_pad=None):
        b, _, t, h, w = inputs.shape
        if t % self.patch_size[0] or h % self.patch_size[1] or w % self.patch_size[2]:
            raise ValueError("Video latent dimensions must be divisible by the DiT patch size")
        if (
            t > len(self.freqs[0])
            or h // self.patch_size[1] > len(self.freqs[1])
            or w // self.patch_size[2] > len(self.freqs[2])
        ):
            raise ValueError("Video exceeds hwm0 RoPE capacity")
        per_frame = (h // self.patch_size[1]) * (w // self.patch_size[2])
        frames = torch.arange(t, device=inputs.device)[None, :, None].expand(b, -1, per_frame).reshape(b, -1)
        valid = torch.ones_like(frames, dtype=torch.bool)
        if frame_pad is not None:
            valid = (~frame_pad[:, :, None]).expand(-1, -1, per_frame).reshape(b, -1)
        return valid, frames

    def prepare_conditioning(
        self,
        inputs,
        context,
        context_mask,
        valid_mask=None,
        frame_ids=None,
        *,
        history_context=None,
        latent_timestamps=None,
    ):
        if valid_mask is None:
            valid_mask, frame_ids = self.build_token_layout(inputs)
        f, h, w = (size // patch for size, patch in zip(inputs.shape[2:], self.patch_size, strict=True))
        grid = torch.meshgrid(*(torch.arange(n, device=self.freqs[0].device) for n in (f, h, w)), indexing="ij")
        rotations = [table[indices] for table, indices in zip(self.freqs, grid, strict=True)]
        freqs = torch.cat(rotations, dim=-1).flatten(0, 2).unsqueeze(1).to(inputs.device)
        history_tokens = None
        history_length = 0
        if latent_timestamps is not None:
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
            spatial = freqs[None, :, :, inverse_freqs.numel() :].expand(inputs.shape[0], -1, -1, -1)
            freqs = torch.cat((temporal, spatial), dim=-1)
        groups = {"video": valid_mask}
        if self.enable_history_packing:
            if (h, w) != (12, 10) or history_context is None:
                raise ValueError("hwm0 history packing requires a 12x10 mosaic grid and request-local history")
            reference = inputs.new_empty((inputs.shape[0], 0, self.dim))
            history_tokens, history_freqs, history_valid = self.history_packing(history_context, reference)
            history_length = history_tokens.shape[1]
            video_freqs = freqs if freqs.ndim == 4 else freqs[None].expand(inputs.shape[0], -1, -1, -1)
            freqs = torch.cat((history_freqs, video_freqs), dim=1)
            head = (torch.arange(f * h * w, device=inputs.device) % (h * w) < 8 * w)[None]
            groups = {
                "history": F.pad(history_valid, (0, f * h * w)),
                "video": F.pad(valid_mask, (history_length, 0)),
                "head": F.pad(valid_mask & head, (history_length, 0)),
                "current_head": F.pad(valid_mask & head & (frame_ids == 0), (history_length, 0)),
            }
            valid_mask = torch.cat((history_valid, valid_mask), dim=1)
            frame_ids = F.pad(frame_ids, (history_length, 0), value=-1)
        elif history_context is not None:
            raise ValueError("History payload requires enabled hwm0 history packing")
        cross_freqs = None
        if getattr(self, "action_clock_hz", None) is not None:
            if latent_timestamps is None:
                raise ValueError("Action-clock RoPE requires video latent timestamps")
            positions = seconds * self.action_clock_hz
            omega = 1 / (
                10000 ** (torch.arange(0, self.mot_head_dim, 2, device=inputs.device).float() / self.mot_head_dim)
            )
            phase = positions[..., None] * omega
            cross_freqs = torch.polar(torch.ones_like(phase), phase).repeat_interleave(h * w, dim=1).unsqueeze(2)
            cross_freqs = F.pad(cross_freqs, (0, 0, 0, 0, history_length, 0), value=1)
        layout = MoTTokenLayout(groups, frame_ids, valid_mask)
        return self._prepare_conditioning(
            inputs,
            context,
            context_mask,
            layout,
            freqs=freqs,
            grid_size=(f, h, w),
            history_tokens=history_tokens,
            history_length=history_length,
            cross_freqs=cross_freqs,
        )

    def _embed_step(self, inputs, timestep, conditioning):
        with torch.amp.autocast("cuda", dtype=torch.float32):
            if self.seperated_timestep:
                if timestep is None:
                    assert inputs.shape[2] == 1, "predict future video, should set timestep"
                    timestep = torch.zeros(inputs.shape[0], dtype=inputs.dtype, device=inputs.device)
                if timestep.ndim == 0:
                    timestep = timestep.unsqueeze(0)
                if timestep.shape[0] == 1 and inputs.shape[0] > 1:
                    timestep = timestep.expand(inputs.shape[0])
                if timestep.shape != (inputs.shape[0],):
                    raise ValueError(f"Video timestep must have shape [{inputs.shape[0]}], got {tuple(timestep.shape)}")
                _, h, w = conditioning.payload["grid_size"]
                tokens_per_frame = h * w
                timestep = torch.cat(
                    [
                        torch.zeros(
                            (inputs.shape[0], tokens_per_frame + conditioning.payload["history_length"]),
                            dtype=inputs.dtype,
                            device=inputs.device,
                        ),
                        timestep[:, None].expand(-1, (inputs.shape[2] - 1) * tokens_per_frame),
                    ],
                    dim=1,
                )
                embedding = sinusoidal_embedding_1d(self.freq_dim, timestep.flatten()).view(
                    inputs.shape[0],
                    -1,
                    self.freq_dim,
                )
                t = self.time_embedding(embedding)
                t_mod = self.time_projection(t).unflatten(2, (6, self.dim))
            else:
                t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
                t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        tokens, _ = self.patchify(inputs)
        if conditioning.payload["history_tokens"] is not None:
            tokens = torch.cat((conditioning.payload["history_tokens"], tokens), dim=1)
        return tokens, {"t": t.to(dtype=inputs.dtype), "t_mod": t_mod.to(dtype=inputs.dtype)}

    def mot_finalize(self, state):
        start = state.payload["history_length"]
        t = state.payload["t"]
        if t.ndim == 3:
            t = t[:, start:]
        return self.unpatchify(self.head(state.tokens[:, start:], t), state.payload["grid_size"])


class HWM0ActionDiT(HWM0DiT):
    def __init__(self, action_dim, state_dim, state_as_action_token=False, specified_action_dim=0, specified_state_dim=None, **kwargs):
        super().__init__(**kwargs)
        self.action_dim = action_dim + specified_action_dim
        self.specified_action_dim = specified_action_dim
        self.specified_state_dim = specified_action_dim if specified_state_dim is None else specified_state_dim
        self.state_as_action_token = state_as_action_token
        self._init_embeddings()
        self.proprio_encoder = (
            None
            if state_as_action_token
            else nn.Sequential(
                nn.Linear(state_dim, self.text_dim),
                nn.SiLU(),
                nn.Linear(self.text_dim, self.text_dim),
            )
        )
        self.action_encoder = nn.Linear(action_dim, self.dim)
        self._init_blocks()
        self.freqs = precompute_freqs_cis(self.attn_hidden_dim // self.num_heads)
        self.head = nn.Linear(self.dim, action_dim)
        if specified_action_dim:
            self.specified_encoder = nn.Linear(specified_action_dim, self.dim, bias=False)
            nn.init.zeros_(self.specified_encoder.weight)
            self.specified_head = nn.Linear(self.dim, specified_action_dim)
            if self.specified_state_dim and self.specified_state_dim != specified_action_dim:
                self.specified_state_encoder = nn.Linear(self.specified_state_dim, self.dim, bias=False)
                nn.init.zeros_(self.specified_state_encoder.weight)


    def prepare_conditioning(self, inputs, context, context_mask, valid_mask=None, frame_ids=None, *, condition=None):
        seq_len = inputs.shape[1] + int(self.state_as_action_token)
        if seq_len > self.freqs.shape[0]:
            raise ValueError("Action token length exceeds RoPE cache")
        extra = {}
        if self.state_as_action_token:
            if condition is None:
                raise ValueError("State-prefix action requires request-local state and dimension masks")
            state, state_mask, action_mask = (condition[k] for k in ("state", "state_mask", "action_mask"))
            if (
                state.shape != (inputs.shape[0], 1, self.action_encoder.in_features + self.specified_state_dim)
                or state_mask.shape != state.shape
                or action_mask.shape != inputs.shape
            ):
                raise ValueError("State-prefix condition shapes do not match actions")
            if self.specified_action_dim:
                extra["specified_action_mask"] = action_mask[..., -self.specified_action_dim :]
            valid = torch.cat((state_mask.any(-1), action_mask.any(-1)), 1)
            if valid_mask is not None:
                valid[:, 1:] &= valid_mask
            extra["observed_state"] = torch.where(state_mask, state, 0)
        else:
            valid = torch.ones(inputs.shape[:2], device=inputs.device, dtype=torch.bool)
        layout = MoTTokenLayout({"action": valid}, frame_ids, valid)
        freqs = self.freqs[:seq_len].view(seq_len, 1, -1).to(inputs.device)
        return self._prepare_conditioning(inputs, context, context_mask, layout, freqs=freqs, **extra)

    def _embed_step(self, inputs, timestep, conditioning):
        if self.state_as_action_token:
            observed = conditioning.payload["observed_state"]
            timestep = timestep[:, None].expand(-1, inputs.shape[1] + 1).clone()
            timestep[:, 0] = 0
        with torch.amp.autocast("cuda", dtype=torch.float32):
            t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep.flatten()))
            t_mod = self.time_projection(t).reshape(*timestep.shape, 6, self.dim)
        if self.specified_action_dim:
            inputs, extra = inputs.split((self.action_encoder.in_features, self.specified_action_dim), dim=-1)
            extra = torch.where(conditioning.payload["specified_action_mask"], extra, 0)
            observed, state_extra = observed.split((self.action_encoder.in_features, self.specified_state_dim), dim=-1)
        if self.state_as_action_token:
            inputs = torch.cat((observed, inputs), 1)
        tokens = self.action_encoder(inputs)
        if self.specified_action_dim:
            if not self.specified_state_dim:
                residual = F.pad(self.specified_encoder(extra), (0, 0, 1, 0))
            elif hasattr(self, "specified_state_encoder"):
                residual = torch.cat((self.specified_state_encoder(state_extra), self.specified_encoder(extra)), 1)
            else:
                residual = self.specified_encoder(torch.cat((state_extra, extra), 1))
            tokens = tokens + residual
        return tokens, {"t_mod": t_mod.to(dtype=inputs.dtype)}

    def mot_finalize(self, state):
        tokens = state.tokens[:, 1:] if self.state_as_action_token else state.tokens
        eef = self.head(tokens)
        return torch.cat((eef, self.specified_head(tokens)), -1) if self.specified_action_dim else eef


@lru_cache(maxsize=32)
def _flash_available(device, dtype, head_dim, *, varlen=False):
    if device.type != "cuda" or dtype not in (torch.float16, torch.bfloat16):
        return False
    try:
        from flash_attn import flash_attn_func

        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            torch.autograd.graph.saved_tensors_hooks(lambda tensor: tensor, lambda tensor: tensor),
        ):
            q = torch.zeros(1, 8, 1, head_dim, device=device, dtype=dtype, requires_grad=True)
            k = torch.zeros_like(q, requires_grad=True)
            v = torch.zeros_like(q, requires_grad=True)
            if varlen:
                from flash_attn import flash_attn_varlen_func

                cu = torch.tensor([0, 8], device=device, dtype=torch.int32)
                flash_attn_varlen_func(q[0], k[0], v[0], cu, cu, 8, 8).sum().backward()
            else:
                flash_attn_func(q, k, v).sum().backward()
            torch.cuda.synchronize(device)
    except (ImportError, OSError) as exc:
        logging.getLogger(__name__).warning("Flash unavailable; using SDPA: %s", exc)
        return False
    except RuntimeError as exc:
        if not any(
            marker in str(exc).lower()
            for marker in (
                "no kernel image",
                "invalid device function",
                "flashattention only supports",
                "unsupported compute capability",
                "not compiled with cuda",
            )
        ):
            raise
        logging.getLogger(__name__).warning("Flash incompatible; using SDPA: %s", exc)
        return False
    return True


@dataclass
class _AttentionLayout:
    query_valid: torch.Tensor
    key_valid: torch.Tensor
    backend: str = "sdpa"
    radius: int | None = None
    mask: torch.Tensor | None = None
    query_indices: torch.Tensor | None = None
    key_indices: torch.Tensor | None = None
    cu_query: torch.Tensor | None = None
    cu_key: torch.Tensor | None = None
    max_query: int = 0
    max_key: int = 0


class HWM0LayerAttention:
    def __init__(self, backend="flash"):
        self.backend = backend
        self._layouts = {}
        self._history_masks = {}

    def _layout(self, query_valid, key_valid, dtype, head_dim, radius=None):
        layout = _AttentionLayout(query_valid, key_valid, radius=radius)
        device = key_valid.device
        if self.backend == "flash" and _flash_available(device, dtype, head_dim):
            if bool(key_valid.all()):
                layout.backend = "flash"
                return layout
            global_window = radius is None or radius >= max(query_valid.shape[1], key_valid.shape[1]) - 1
            if global_window and _flash_available(device, dtype, head_dim, varlen=True):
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
        if radius is not None:
            qi = torch.arange(query_valid.shape[1], device=device)[:, None]
            ki = torch.arange(key_valid.shape[1], device=device)[None, :]
            layout.mask = layout.mask & ((qi - ki).abs() <= radius)[None, None]
        return layout

    @staticmethod
    def _video_spec(expert, state, kind):
        frames, height, width = state.payload["grid_size"]
        radius = None if kind == "FA" else expert.window_size * height * width
        dilated = kind == "DSWA" and expert.dilated_length > 1 and frames // expert.dilated_length > 1
        return radius, dilated

    @staticmethod
    def _dilated_valid(valid, frames, length, dilation):
        pad = dilation * length - frames * length % (dilation * length)
        return (
            F.pad(valid, (0, pad), value=True)
            .reshape(valid.shape[0], -1, dilation, length)
            .permute(0, 2, 1, 3)
            .reshape(valid.shape[0] * dilation, -1)
        )

    @staticmethod
    def _attention_dtype(expert, state):
        dtype = state.tokens.dtype
        for block in expert.blocks:
            if not block.use_linear_attn:
                dtype = torch.promote_types(dtype, block.self_attn.norm_q.weight.dtype)
                dtype = torch.promote_types(dtype, block.self_attn.norm_k.weight.dtype)
        return dtype

    def prepare(self, branches):
        prepared = HWM0LayerAttention(self.backend)
        by_name = {branch.name: branch for branch in branches}
        video = by_name.get("video")
        video_valid = None
        video_dtype = None
        if video is not None:
            expert, state = video.expert, video.state
            history_length = state.payload.get("history_length", 0)
            dtype = video_dtype = self._attention_dtype(expert, state)
            video_valid = state.layout.valid_mask[:, history_length:]
            frames, height, width = state.payload["grid_size"]
            for kind in set(expert.layers_settings) - {"GATED"}:
                radius, dilated = self._video_spec(expert, state, kind)
                key = (radius, dilated)
                if history_length:
                    if key not in prepared._history_masks:
                        prepared._history_masks[key] = self._history_mask(expert, state, kind)
                elif key not in prepared._layouts:
                    valid = video_valid
                    if dilated:
                        valid = self._dilated_valid(valid, frames, height * width, expert.dilated_length)
                    prepared._layouts[key] = self._layout(valid, valid, dtype, expert.mot_head_dim, radius)
        action = by_name.get("action")
        if action is not None:
            valid = action.state.layout.valid_mask
            dtype, head_dim = self._attention_dtype(action.expert, action.state), action.expert.mot_head_dim
            prepared._layouts["action"] = self._layout(valid, valid, dtype, head_dim)
            if video_valid is not None:
                prepared._layouts["action_video"] = self._layout(
                    valid,
                    torch.cat((video_valid, valid), 1),
                    dtype if video_dtype is None else torch.promote_types(dtype, video_dtype),
                    head_dim,
                )
        return prepared

    def _attend(self, q, k, v, key_valid, query_valid, radius=None, *, layout=None):
        if layout is None:
            layout = self._layout(query_valid, key_valid, q.dtype, q.shape[-1], radius)
        if layout.backend == "flash":
            from flash_attn import flash_attn_func

            result = flash_attn_func(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                window_size=(-1, -1) if layout.radius is None else (layout.radius, layout.radius),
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

    def _video(self, expert, state, io, layer_idx):
        if io.attention_output is not None:
            return io.attention_output
        if state.payload.get("history_length", 0):
            return self._video_with_history(expert, state, io, layer_idx)
        q, k, v = io.q, io.k, io.v
        valid = state.layout.valid_mask
        frames, hp, wp = state.payload["grid_size"]
        length = hp * wp
        kind = expert.layers_settings[layer_idx]
        radius, dilated = self._video_spec(expert, state, kind)
        layout = self._layouts.get((radius, dilated))
        dilation = expert.dilated_length
        if not dilated:
            return self._attend(q, k, v, valid, valid, radius, layout=layout)
        pad = dilation * length - q.shape[2] % (dilation * length)
        batch, heads, seq, width = q.shape

        def pack(x):
            x = F.pad(x, (0, 0, 0, pad))
            return (
                x.reshape(batch, heads, -1, dilation, length, width)
                .permute(0, 3, 1, 2, 4, 5)
                .reshape(batch * dilation, heads, -1, width)
            )

        packed_valid = self._dilated_valid(valid, frames, length, dilation) if layout is None else layout.key_valid
        out = self._attend(pack(q), pack(k), pack(v), packed_valid, packed_valid, radius, layout=layout)
        return (
            out.reshape(batch, dilation, heads, -1, length, width)
            .permute(0, 2, 3, 1, 4, 5)
            .reshape(batch, heads, seq + pad, width)[:, :, :seq]
        )

    def _video_with_history(self, expert, state, io, layer_idx):
        kind = expert.layers_settings[layer_idx]
        spec = self._video_spec(expert, state, kind)
        plan = self._history_masks.get(spec)
        mask, pad = self._history_mask(expert, state, kind) if plan is None else plan
        out = F.scaled_dot_product_attention(
            io.q, F.pad(io.k, (0, 0, 0, pad)), F.pad(io.v, (0, 0, 0, pad)), attn_mask=mask[:, None]
        )
        return out * state.layout.valid_mask[:, None, :, None]

    def _history_mask(self, expert, state, kind):
        history_length = state.payload["history_length"]
        frames, height, width = state.payload["grid_size"]
        length = height * width
        seq = frames * length
        dilation = expert.dilated_length
        dilated = kind == "DSWA" and dilation > 1 and frames // dilation > 1
        pad = dilation * length - seq % (dilation * length) if dilated else 0
        device = state.layout.valid_mask.device
        qpos = torch.arange(seq, device=device)
        kpos = torch.arange(seq + pad, device=device)
        if dilated:
            qgroup, kgroup = qpos // length % dilation, kpos // length % dilation
            qpos = qpos // (dilation * length) * length + qpos % length
            kpos = kpos // (dilation * length) * length + kpos % length
            visible = qgroup[:, None] == kgroup[None]
        else:
            visible = torch.ones((seq, seq + pad), dtype=torch.bool, device=device)
        if kind != "FA":
            visible &= (qpos[:, None] - kpos[None]).abs() <= expert.window_size * length
        valid = state.layout.valid_mask
        key_valid = F.pad(valid, (0, pad), value=True)
        mask = torch.zeros(
            (valid.shape[0], history_length + seq, history_length + seq + pad), dtype=torch.bool, device=device
        )
        mask[:, history_length:, history_length:] = visible
        groups = state.layout.groups
        mask[:, history_length:, :history_length] = groups["head"][:, history_length:, None]
        mask[:, :history_length, :history_length] = True
        mask[:, :history_length, history_length : history_length + seq] = groups["current_head"][
            :, None, history_length:
        ]
        mask &= key_valid[:, None, :]
        return mask, pad

    def _action(self, action, state, video_k, video_v, video_valid):
        key, value = action.k, action.v
        layout = self._layouts.get("action" if video_k is None else "action_video")
        valid = state.layout.valid_mask if layout is None else layout.key_valid
        if video_k is not None:
            key, value = torch.cat((video_k, key), 2), torch.cat((video_v, value), 2)
            if layout is None:
                valid = torch.cat((video_valid, valid), 1)
        return self._attend(action.q, key, value, valid, state.layout.valid_mask, layout=layout)


    def __call__(self, layer_idx, names, experts, states, ios):
        by_name = dict(zip(names, range(len(names)), strict=True))
        if "video" not in by_name or set(names) - {"video", "action"}:
            raise ValueError("hwm0 layer attention requires video and optional action")
        vi = by_name["video"]
        video = self._video(experts[vi], states[vi], ios[vi], layer_idx)
        result = {"video": video}
        if "action" in by_name:
            ai = by_name["action"]
            start = states[vi].payload.get("history_length", 0)
            result["action"] = self._action(
                ios[ai],
                states[ai],
                (
                    None
                    if ios[vi].k is None
                    else (ios[vi].cross_k if ios[vi].cross_k is not None else ios[vi].k)[:, :, start:]
                ),
                None if ios[vi].v is None else ios[vi].v[:, :, start:],
                states[vi].layout.valid_mask[:, start:],
            )
        return tuple(result[name] for name in names)
