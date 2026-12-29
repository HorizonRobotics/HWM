# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Joint video and action transformer for HWM-0."""

from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from accelerate import init_empty_weights
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from hwm.utils.model_io import load_config, load_weights, resolve_model, validate_config

from .dit import ActionDiT, ActionInputs, DiTConfig, VideoDiT
from .dit.attention import CrossAttention, JointAttention
from .dit.blocks import ActionCondition, VideoCondition
from .dit.history_packing import HistoryLatents


@dataclass(frozen=True)
class Conditioning:
    video: VideoCondition
    action: ActionCondition
    planner_tokens: Tensor | None
    attention: JointAttention


class HWM0(nn.Module):
    """Joint video and action velocity predictor for a single flow step."""

    def __init__(self, config: dict, checkpoint_layers: int = 0):
        super().__init__()
        self.config = config
        cfg = config["model"]
        self.video_dit = VideoDiT(
            common=cfg["common"], action_hz=config["interface"]["action_hz"],
            explicit_gating=cfg.get("inference_numerics") == "explicit", **cfg["video"],
        )
        self.action_dit = ActionDiT(common=cfg["common"], **cfg["action"])
        self.times = cfg["latent_timestamps"]
        layers = cfg["common"]["num_layers"]
        self.checkpointed = {i * layers // checkpoint_layers for i in range(checkpoint_layers)}

    def _attach_planner(self, cfg, path, *, pretrained=False):
        from .vlm.planner import Planner

        video_dit = self.video_dit
        self.planner = Planner(cfg, path, pretrained=pretrained)
        self.planner_cross_attn = nn.ModuleList()
        for block in video_dit.blocks:
            cross_attn = block.cross_attn
            layer = CrossAttention(
                video_dit.dim, cross_attn.attn_head_dim, cross_attn.num_heads, video_dit.eps
            )
            nn.init.zeros_(layer.o.weight)
            nn.init.zeros_(layer.o.bias)
            self.planner_cross_attn.append(layer)

    @staticmethod
    def resolve_config(pretrained_config, *, processor, overrides):
        """Inherit the backbone, then apply the target processor and recipe in order."""
        base = pretrained_config["model"]
        # The source robot, extra heads, planner and prompt overrides are task-specific.
        model = {
            "common": {k: base["common"][k] for k in DiTConfig.__annotations__},
            "video": base["video"],
            "action": {k: base["action"][k] for k in ("action_dim", "dim", "ffn_dim", "attn_hidden_dim")},
            "text": {k: base["text"][k] for k in (
                "user_prompt_template", "system_prompt", "optional_separator", "assistant_prompt_template",
                "observation_prompt", "max_pixels", "tokenizer_max_len",
            )},
            "video_shift": base["video_shift"],
            "action_shift": base["action_shift"],
            "latent_timestamps": base["latent_timestamps"],
        }

        def merge(defaults, updates):
            # Merge mappings only: channel lists and affine groups replace the entire list.
            result = defaults.copy()
            for key, value in updates.items():
                if isinstance(value, dict) and isinstance(result.get(key), dict):
                    value = merge(result[key], value)
                result[key] = value
            return result

        settings = {k: v for k, v in processor.items() if k != "interface"}
        target = {"model": merge(model, settings), "interface": processor["interface"]}
        config = deepcopy(merge(target, overrides))
        for kind in ("state", "action"):
            size = config["interface"][kind]["size"]
            config["model"].setdefault(f"{kind}_indices", list(range(size)))
        validate_config(config)
        return config

    @classmethod
    def from_pretrained(
        cls, folder: str | Path, *, pretrained_config: dict | None = None,
        finetune_config: dict | None = None, planner_init: str | Path | None = None, **kwargs
    ) -> "HWM0":
        """Reuse an already loaded checkpoint config, or read it from folder.

        Only fine-tuning can extend the saved architecture. A new planner
        additionally requires planner_init.
        """
        if pretrained_config is None:
            folder = resolve_model(folder)
            pretrained_config = load_config(folder)
        else:
            folder = Path(folder).expanduser()
        base = pretrained_config["model"]
        target = pretrained_config if finetune_config is None else finetune_config
        cfg = target["model"]
        adding_planner = "planner" in cfg and "planner" not in base
        if adding_planner != (planner_init is not None):
            raise ValueError("Provide --planner-init only when adding a new planner to a base model")
        if "planner" in base and "planner" not in cfg:
            raise ValueError("A planner checkpoint requires a planner recipe")

        with init_empty_weights(include_buffers=False):
            model = cls(target, **kwargs)
            if "planner" in base:
                model._attach_planner(cfg, folder / "planner")
        state = load_weights(folder, base)
        action = model.action_dit
        if action.specified_action_dim and not base["action"].get("specified_action_dim"):
            if any(k.startswith("action_dit.specified_") for k in state):
                raise ValueError("Pretrained action head disagrees with transformer/config.json")
            dtype = state["action_dit.head.weight"].dtype
            adapter = action.specified_head
            head = nn.Linear(adapter.in_features, adapter.out_features, dtype=dtype)
            state.update({"action_dit.specified_head." + k: v for k, v in head.state_dict().items()})
            state["action_dit.specified_encoder.weight"] = torch.zeros(action.specified_encoder.weight.shape, dtype=dtype)
            if hasattr(action, "specified_state_encoder"):
                state["action_dit.specified_state_encoder.weight"] = torch.zeros(
                    action.specified_state_encoder.weight.shape, dtype=dtype,
                )
        model.load_state_dict(state, strict=True, assign=True)
        if adding_planner:
            # New cross-attention starts at zero and has no checkpoint keys.
            model._attach_planner(cfg, planner_init, pretrained=True)
        return model

    def prepare_conditioning(
        self,
        video: Tensor,
        action: Tensor,
        context: Tensor,
        context_mask: Tensor | None,
        history: HistoryLatents,
        action_inputs: ActionInputs,
        frame_pad: Tensor | None = None,
        *,
        planner_tokens: Tensor | None = None,
    ) -> Conditioning:
        """Cache static inputs for all denoising steps.

        Text context [B,S,D] and its valid mask [B,S] condition both branches.
        Planner tokens [B,K,D_video] condition only non-history video tokens.
        True entries in frame_pad [B,T] mark padded latent frames.
        Noisy video and action values are embedded afresh in each forward pass.
        """
        video_dit, action_dit = self.video_dit, self.action_dit
        times = torch.tensor(self.times, dtype=torch.float64, device=video.device).expand(len(video), -1)
        video_condition = video_dit.prepare_conditioning(
            video, context, context_mask, frame_pad, history, times
        )
        action_condition = action_dit.prepare_conditioning(action, context, context_mask, action_inputs)
        return Conditioning(
            video_condition, action_condition, planner_tokens,
            JointAttention(video_dit, action_dit, video_condition, action_condition)
        )

    def forward(
        self, video: Tensor, action: Tensor, video_t: Tensor, action_t: Tensor, conditioning: Conditioning
    ) -> tuple[Tensor, Tensor]:
        """Predict video [B,C,T,H,W] and action [B,L,D] velocities at per-sample times [B]."""
        video_dit, action_dit = self.video_dit, self.action_dit
        video_condition, action_condition = conditioning.video, conditioning.action
        video_tokens, video_time_embedding, video_modulation = video_dit.prepare_step(
            video, video_t, video_condition
        )
        action_tokens, action_modulation = action_dit.prepare_step(action, action_t, action_condition)

        def joint_block(i, video_tokens, action_tokens):
            planner = None
            if conditioning.planner_tokens is not None:
                planner = self.planner_cross_attn[i], conditioning.planner_tokens
            video_tokens, video_kv = video_dit.blocks[i](
                video_tokens, video_condition, video_modulation, conditioning.attention, planner=planner
            )
            action_tokens, _ = action_dit.blocks[i](
                action_tokens, action_condition, action_modulation, conditioning.attention, video_kv=video_kv
            )
            return video_tokens, action_tokens

        for i in range(video_dit.num_layers):
            if i in self.checkpointed:
                video_tokens, action_tokens = checkpoint(
                    partial(joint_block, i), video_tokens, action_tokens, use_reentrant=False
                )
            else:
                video_tokens, action_tokens = joint_block(i, video_tokens, action_tokens)
        return (
            video_dit.finalize(video_tokens, video_time_embedding, video_condition),
            action_dit.finalize(action_tokens),
        )
