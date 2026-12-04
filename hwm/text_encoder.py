# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Shijie LIAN/ Huazhong University of Science & Technology] in [2026].
# Design and Merged by [Jinhui YE / HKUST University] in [2026].

import importlib
import os
from copy import copy
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoProcessor
from transformers.modeling_outputs import CausalLMOutputWithPast

from transformers.utils import (
    is_flash_attn_2_available as has_flash_attn,
)  # unified flash-attn detection (GPU / NPU)
from hwm.weights import build_model_for_loading
from logging import getLogger

try:
    from transformers import Qwen3_5ForConditionalGeneration
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5TextRotaryEmbedding,
        Qwen3_5VisionRotaryEmbedding,
    )
except ImportError as import_error:
    raise ImportError(
        "Qwen3.5 model class is unavailable. Please install transformers >= 5.2.0 or check your transformers version."
    ) from import_error

logger = getLogger(__name__)

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = 248056
VIDEO_TOKEN_INDEX = 248057
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_VIDEO_TOKEN = "<video>"


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return bool(default)
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value, got {value!r}")


def _resolve_qwen35_attn_implementation(configured: str) -> tuple[str, str]:
    """Resolve an optional inference-only attention backend override."""

    configured = str(configured).strip().lower()
    override = os.getenv("HWM_QWEN35_ATTN_IMPLEMENTATION", "").strip().lower()
    if override:
        allowed = {"flash_attention_2", "sdpa", "eager"}
        if override not in allowed:
            raise ValueError(
                "HWM_QWEN35_ATTN_IMPLEMENTATION must be one of "
                f"{sorted(allowed)}, got {override!r}"
            )
        return override, "environment"
    return configured, "config"


def _apply_causal_activation(
    hidden_states: torch.Tensor,
    activation: str | None,
) -> torch.Tensor:
    normalized = str(activation or "silu").lower()
    if normalized in {"silu", "swish"}:
        return F.silu(hidden_states)
    if normalized == "relu":
        return F.relu(hidden_states)
    raise ValueError(
        "Qwen3.5 safe causal-conv fallback supports silu/swish/relu, "
        f"got activation={activation!r}"
    )


def _safe_causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    seq_idx=None,
    **_kwargs,
) -> torch.Tensor:
    """Torch equivalent of Qwen3.5's full-sequence causal depthwise conv."""

    if seq_idx is not None:
        raise RuntimeError(
            "Qwen3.5 safe causal-conv fallback does not support packed seq_idx"
        )
    if x.ndim != 3 or weight.ndim != 2 or weight.shape[0] != x.shape[1]:
        raise ValueError(
            "Qwen3.5 causal-conv expects x=[B,C,T], weight=[C,K], got "
            f"x={tuple(x.shape)}, weight={tuple(weight.shape)}"
        )
    sequence_length = int(x.shape[-1])
    output = F.conv1d(
        x,
        weight.unsqueeze(1),
        bias,
        padding=int(weight.shape[-1]) - 1,
        groups=int(x.shape[1]),
    )[..., :sequence_length]
    return _apply_causal_activation(output, activation).to(dtype=x.dtype)


def _safe_causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    **_kwargs,
) -> torch.Tensor:
    """Torch equivalent of Qwen3.5's cached causal-conv update."""

    if x.ndim != 3 or conv_state.ndim != 3 or weight.ndim != 2:
        raise ValueError(
            "Qwen3.5 cached causal-conv expects x/state rank 3 and weight rank 2"
        )
    sequence_length = int(x.shape[-1])
    state_length = int(conv_state.shape[-1])
    combined = torch.cat([conv_state, x], dim=-1).to(dtype=weight.dtype)
    conv_state.copy_(combined[..., -state_length:])
    output = F.conv1d(
        combined,
        weight.unsqueeze(1),
        bias,
        groups=int(x.shape[1]),
    )[..., -sequence_length:]
    return _apply_causal_activation(output, activation).to(dtype=x.dtype)


def _qwen35_modeling_module(model_or_class):
    module_name = getattr(model_or_class, "__module__", None)
    if module_name is None:
        module_name = model_or_class.__class__.__module__
    return importlib.import_module(module_name)


def _prepare_safe_qwen35_kernels(
    model_cls,
    *,
    safe_causal_conv: bool,
    safe_fla: bool,
):
    """Select reference kernels before model construction when possible."""

    modeling_module = _qwen35_modeling_module(model_cls)
    if safe_causal_conv:
        if hasattr(modeling_module, "causal_conv1d_fn"):
            modeling_module.causal_conv1d_fn = _safe_causal_conv1d_fn
        if hasattr(modeling_module, "causal_conv1d_update"):
            modeling_module.causal_conv1d_update = _safe_causal_conv1d_update
    if safe_fla:
        for name in (
            "chunk_gated_delta_rule",
            "fused_recurrent_gated_delta_rule",
            "FusedRMSNormGated",
        ):
            if hasattr(modeling_module, name):
                setattr(modeling_module, name, None)
        if hasattr(modeling_module, "is_fast_path_available"):
            modeling_module.is_fast_path_available = False
    return modeling_module


def _install_safe_qwen35_causal_conv(
    model: nn.Module,
    modeling_module=None,
) -> int:
    """Replace only causal-conv CUDA extensions; retain FA2 and FLA."""

    modeling_module = (
        _qwen35_modeling_module(model) if modeling_module is None else modeling_module
    )
    # Newer Transformers calls module globals, while 5.2 stores the functions
    # on every GatedDeltaNet instance. Cover both without touching attention or
    # gated-delta-rule kernels.
    if hasattr(modeling_module, "causal_conv1d_fn"):
        modeling_module.causal_conv1d_fn = _safe_causal_conv1d_fn
    if hasattr(modeling_module, "causal_conv1d_update"):
        modeling_module.causal_conv1d_update = _safe_causal_conv1d_update

    replaced = 0
    for module in model.modules():
        if not hasattr(module, "causal_conv1d_fn"):
            continue
        module.causal_conv1d_fn = _safe_causal_conv1d_fn
        module.causal_conv1d_update = _safe_causal_conv1d_update
        replaced += 1
    return replaced


def _install_safe_qwen35_fla(
    model: nn.Module,
    modeling_module=None,
) -> int:
    """Use HF reference GatedDeltaNet/RMSNorm while retaining FA2."""

    modeling_module = (
        _qwen35_modeling_module(model) if modeling_module is None else modeling_module
    )
    chunk_reference = getattr(modeling_module, "torch_chunk_gated_delta_rule", None)
    recurrent_reference = getattr(
        modeling_module, "torch_recurrent_gated_delta_rule", None
    )
    norm_reference = getattr(modeling_module, "Qwen3_5RMSNormGated", None)
    if not all(
        callable(reference)
        for reference in (chunk_reference, recurrent_reference, norm_reference)
    ):
        raise RuntimeError(
            "The active Transformers Qwen3.5 implementation does not expose "
            "the reference GatedDeltaNet kernels required by "
            "HWM_QWEN35_DISABLE_FLA=1"
        )

    replaced = 0
    for module in model.modules():
        if not hasattr(module, "chunk_gated_delta_rule"):
            continue
        module.chunk_gated_delta_rule = chunk_reference
        module.recurrent_gated_delta_rule = recurrent_reference
        current_norm = getattr(module, "norm", None)
        if current_norm is not None and not isinstance(current_norm, norm_reference):
            weight = getattr(current_norm, "weight", None)
            if not torch.is_tensor(weight):
                raise RuntimeError(
                    "Cannot replace Qwen3.5 fused gated RMSNorm without weight"
                )
            safe_norm = norm_reference(
                int(module.head_v_dim),
                eps=float(module.layer_norm_epsilon),
            ).to(device=weight.device, dtype=weight.dtype)
            with torch.no_grad():
                safe_norm.weight.copy_(weight)
            module.norm = safe_norm
        replaced += 1
    return replaced


def _fresh_buffers(module, device):
    # Recompute from configuration, never upcast already rounded BF16 values.
    with torch.device(device):
        if isinstance(module, Qwen3_5TextRotaryEmbedding):
            reference = Qwen3_5TextRotaryEmbedding(module.config, device=device)
        else:
            reference = Qwen3_5VisionRotaryEmbedding(module.dim, module.theta)
    return reference._buffers


class _FP32RotaryBuffers:
    def _apply(self, fn, recurse=True):
        original = {
            name: value for name, value in self._buffers.items() if value is not None
        }
        result = super()._apply(fn, recurse=recurse)
        fresh = None
        for name, value in original.items():
            destination = self._buffers[name].device
            if value.is_meta and destination.type != "meta":
                if fresh is None:
                    fresh = _fresh_buffers(self, destination)
                self._buffers[name] = fresh[name]
            else:
                # Preserve the pre-conversion values; .float() on the converted
                # buffer would retain BF16 rounding. Device migration still occurs.
                self._buffers[name] = value.to(device=destination, dtype=torch.float32)
        return result


class FP32Qwen35TextRotaryEmbedding(_FP32RotaryBuffers, Qwen3_5TextRotaryEmbedding):
    """Native Qwen text RoPE math with dtype-stable nonpersistent buffers."""


class FP32Qwen35VisionRotaryEmbedding(_FP32RotaryBuffers, Qwen3_5VisionRotaryEmbedding):
    """Native Qwen vision RoPE math with dtype-stable nonpersistent buffers."""


def protect_qwen35_rope(model: torch.nn.Module) -> int:
    """Protect a freshly constructed/loaded Qwen, without global HF patches.

    Parameter names, state-dict keys, forward math and nonpersistent-buffer
    semantics stay native. Call before dtype conversion; already rounded
    initialization buffers are rebuilt from configuration. Repeated calls are
    no-ops, preserving any native dynamic-RoPE updates during execution.
    """
    count = 0
    for module in model.modules():
        if isinstance(module, _FP32RotaryBuffers):
            count += 1
            continue
        if type(module) is Qwen3_5TextRotaryEmbedding:
            protected_type = FP32Qwen35TextRotaryEmbedding
        elif type(module) is Qwen3_5VisionRotaryEmbedding:
            protected_type = FP32Qwen35VisionRotaryEmbedding
        else:
            continue
        if any(
            value is not None and value.dtype != torch.float32
            for value in module._buffers.values()
        ):
            fresh = _fresh_buffers(module, module.inv_freq.device)
            for name in module._buffers:
                if name in fresh:
                    module._buffers[name] = fresh[name]
        # Change only this instance; native constructors remain untouched.
        module.__class__ = protected_type
        count += 1
    return count


@dataclass
class QwenPromptPreparer:
    """Pickleable CPU prompt preparation; owns no model or CUDA tensors."""

    processor: object
    tokenizer_max_length: int
    system_prompt: str | None
    chat_template: str | None
    add_generation_prompt: bool
    feature_selection: str
    enable_thinking: bool | None

    @property
    def tokenizer(self):
        return self.processor.tokenizer

    def prepare_condition_inputs(
        self,
        conditions,
        images=None,
        *,
        observation_prompt="",
        max_pixels=448 * 448,
        continue_final_message=False,
        padding_side=None,
        append_to_generation_prompt=False,
    ):
        """Render framework-owned roles and optional images, retaining protected tokens."""
        if not conditions or (images is not None and len(conditions) != len(images)):
            raise ValueError(
                "Chat conditioning needs one condition and optional image group per sample"
            )
        if self.feature_selection not in {"all", "user_text_and_suffix"}:
            raise ValueError(
                "Role/image conditioning requires feature_selection=all or user_text_and_suffix"
            )
        select_user = self.feature_selection != "all"
        if select_user and not self.tokenizer.is_fast:
            raise ValueError(
                "User feature selection requires a fast tokenizer with character offsets"
            )
        options = {"tokenize": False}
        if self.enable_thinking is not None:
            options["enable_thinking"] = self.enable_thinking
        if self.chat_template is not None:
            options["chat_template"] = self.chat_template
        chats, prefixes = [], []
        groups = [[] for _ in conditions] if images is None else images
        observation_prompts = (
            [observation_prompt] * len(conditions)
            if isinstance(observation_prompt, str)
            else observation_prompt
        )
        for condition, group, observation in zip(
            conditions, groups, observation_prompts, strict=True
        ):
            if (
                not isinstance(condition, dict)
                or not isinstance(condition.get("user"), str)
                or any(
                    value is not None and not isinstance(value, str)
                    for value in condition.values()
                )
            ):
                raise ValueError(
                    "Chat role contents must be strings (system/assistant may be null)"
                )
            if images is not None and (
                not group or any(image is None for image in group)
            ):
                raise ValueError(
                    "Image conditioning requires current observation images"
                )
            system = (
                [{"role": "system", "content": condition["system"]}]
                if condition.get("system")
                else []
            )
            content = []
            if group:
                if "<image>" in observation:
                    chunks = observation.split("<image>")
                    if len(chunks) != len(group) + 1:
                        raise ValueError(
                            "Observation placeholders must match the image count"
                        )
                    for chunk in chunks[:-1]:
                        content.extend(
                            [{"type": "text", "text": chunk}, {"type": "image"}]
                        )
                    content.append({"type": "text", "text": chunks[-1]})
                else:
                    if observation:
                        content.append({"type": "text", "text": observation})
                    content.extend({"type": "image"} for _ in group)
            content.append({"type": "text", "text": condition["user"]})
            messages = [*system, {"role": "user", "content": content}]
            continuation_marker = None
            if (
                condition.get("assistant") is not None
                and not append_to_generation_prompt
            ):
                assistant = condition["assistant"]
                if continue_final_message:
                    # Qwen templates normalize explicit think blocks, so HF's
                    # raw-final-message lookup can fail. Cut at a unique marker
                    # in the template-rendered assistant, preserving its format.
                    continuation_marker = "__HWM_ASSISTANT_CONTINUATION__"
                    while any(
                        continuation_marker in (value or "")
                        for value in condition.values()
                    ):
                        continuation_marker += "_"
                    assistant += continuation_marker
                messages.append(
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": assistant}],
                    }
                )
            elif continue_final_message:
                raise ValueError("Assistant continuation requires an assistant prefix")
            chat = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=(
                    True
                    if append_to_generation_prompt
                    else (
                        False if continue_final_message else self.add_generation_prompt
                    )
                ),
                **options,
            )
            if continuation_marker is not None:
                if chat.count(continuation_marker) != 1:
                    raise ValueError(
                        "Cannot resolve the rendered assistant continuation boundary"
                    )
                chat = chat.partition(continuation_marker)[0]
            if append_to_generation_prompt:
                chat += condition.get("assistant") or ""
            if select_user:
                marker = "__HWM_CHAT_CONTENT_BOUNDARY__"
                while marker in chat:
                    marker += "_"
                marked = self.processor.apply_chat_template(
                    [
                        *system,
                        {"role": "user", "content": [{"type": "text", "text": marker}]},
                    ],
                    add_generation_prompt=self.add_generation_prompt,
                    **options,
                )
                if marked.count(marker) != 1:
                    raise ValueError("Cannot locate user content in chat template")
                prefix = marked.partition(marker)[0]
                if not chat.startswith(prefix):
                    raise ValueError("Chat template has a content-dependent prefix")
                prefixes.append(len(prefix))
            chats.append(chat)
        inputs = self.processor(
            text=chats,
            images=None
            if images is None
            else [image for group in groups for image in group],
            padding=True,
            truncation=False,
            return_tensors="pt",
            **({"padding_side": padding_side} if padding_side is not None else {}),
            **({"return_offsets_mapping": True} if select_user else {}),
            **(
                {"images_kwargs": {"max_pixels": max_pixels, "do_resize": True}}
                if images is not None
                else {}
            ),
        )
        if inputs["input_ids"].shape[1] > self.tokenizer_max_length:
            raise ValueError(
                "tokenizer_max_len would truncate chat conditions; increase it"
            )
        selected = inputs["attention_mask"].bool()
        if select_user:
            offsets = inputs.pop("offset_mapping")
            content_tokens = selected & (
                offsets[..., 1] > torch.tensor(prefixes)[:, None]
            )
            if not content_tokens.any(dim=1).all():
                raise ValueError("No user content tokens remain")
            first = content_tokens.long().argmax(dim=1)
            selected &= (
                torch.arange(selected.shape[1], device=selected.device)[None]
                >= first[:, None]
            )
        return inputs, selected


class _QWen3_5_VL_Interface(nn.Module):
    """
    This exists because of the diversity of VLMs, so we encapsulate the changes here.
    Lightweight wrapper around Qwen3.5-VL (Qwen3_5ForConditionalGeneration).

    Purpose:
        - Unify interface with other VLM backends (CausalLM-like usage).
        - Centralize preprocessing (tokenization + multimodal packing).
        - Provide consistent forward / generate signatures and text features.

    Accepts either the existing framework config or standalone component arguments;
    text encoding and VLM execution share model loading, backend policy and RoPE protection.

    """

    def __init__(
        self,
        config: Optional[dict] = None,
        *,
        pretrained_model_name_or_path: Optional[str] = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        attn_implementation: str = "sdpa",
        require_attn_implementation: bool = False,
        padding_side: str = "left",
        tokenizer_max_length: int = 1024,
        system_prompt: Optional[str] = None,
        chat_template: Optional[str] = None,
        add_generation_prompt: bool = False,
        feature_selection: str = "user_text",
        enable_thinking: Optional[bool] = None,
        init_from_config_only: bool = False,
        **kwargs,
    ):
        """
        Initialize the Qwen3.5-VL wrapper.
        Following https://huggingface.co/Qwen/Qwen3.5-VL-4B-Instruct

        """
        super().__init__()

        if feature_selection not in {"all", "user_text", "user_text_and_suffix"}:
            raise ValueError(
                "text.feature_selection must be all, user_text or user_text_and_suffix"
            )
        qwenvl_config = config.framework.get("qwenvl", {}) if config is not None else {}
        model_id = pretrained_model_name_or_path or qwenvl_config.get(
            "base_vlm", "Qwen/Qwen3.5-VL-4B-Instruct"
        )
        attn_implementation, attn_source = _resolve_qwen35_attn_implementation(
            qwenvl_config.get("attn_implementation", attn_implementation)
        )
        require_attn_implementation = bool(
            qwenvl_config.get(
                "require_attn_implementation", require_attn_implementation
            )
        )
        # Fallback to sdpa if flash_attention_2 is requested but flash_attn is not installed
        if attn_implementation == "flash_attention_2":
            if not has_flash_attn():
                if require_attn_implementation:
                    raise RuntimeError(
                        "Qwen3.5 was configured with required flash_attention_2, but flash-attn is unavailable."
                    )
                print("[WARNING] flash_attn not installed, falling back to sdpa")
                attn_implementation = "sdpa"
        print(
            f"[Qwen3.5] attn_implementation={attn_implementation} (source={attn_source})",
            flush=True,
        )

        use_safe_causal_conv = _env_flag(
            "HWM_QWEN35_DISABLE_CAUSAL_CONV1D", default=False
        )
        use_safe_fla = _env_flag("HWM_QWEN35_DISABLE_FLA", default=False)
        modeling_module = _prepare_safe_qwen35_kernels(
            Qwen3_5ForConditionalGeneration,
            safe_causal_conv=use_safe_causal_conv,
            safe_fla=use_safe_fla,
        )

        if init_from_config_only:
            hf_config = Qwen3_5ForConditionalGeneration.config_class.from_pretrained(
                model_id
            )

            def skeleton():
                result = Qwen3_5ForConditionalGeneration._from_config(
                    hf_config,
                    attn_implementation=attn_implementation,
                    dtype=torch_dtype,
                )
                # Protect nonpersistent rotary buffers before any dtype conversion.
                protect_qwen35_rope(result)
                return result

            model = build_model_for_loading(
                skeleton, torch_dtype=torch_dtype, on_meta=True
            )
            # Parameter registration on meta can break tied embedding aliases.
            model.tie_weights()
        else:
            model = Qwen3_5ForConditionalGeneration.from_pretrained(
                model_id,
                attn_implementation=attn_implementation,
                dtype=torch_dtype,
            )
            protect_qwen35_rope(model)

        if use_safe_causal_conv:
            replaced = _install_safe_qwen35_causal_conv(
                model, modeling_module=modeling_module
            )
            print(f"[Qwen3.5] causal_conv1d=torch_safe (layers={replaced})", flush=True)
        if use_safe_fla:
            replaced = _install_safe_qwen35_fla(model, modeling_module=modeling_module)
            print(
                f"[Qwen3.5] gated_delta_net=torch_safe (layers={replaced}; FA2 unchanged)",
                flush=True,
            )
        self.causal_conv1d_backend = "torch_safe" if use_safe_causal_conv else "auto"
        self.fla_backend = "torch_safe" if use_safe_fla else "auto"

        processor = AutoProcessor.from_pretrained(model_id)
        processor.tokenizer.padding_side = padding_side

        self.model = model
        self.processor = processor
        self.config = config
        self.compute_dtype = torch_dtype
        self.tokenizer_max_length = tokenizer_max_length
        self.system_prompt = system_prompt
        self.chat_template = chat_template
        self.add_generation_prompt = add_generation_prompt
        self.feature_selection = feature_selection
        self.enable_thinking = qwenvl_config.get("enable_thinking", enable_thinking)
        self.attn_implementation = str(attn_implementation)
        self.attn_implementation_source = str(attn_source)

        if str(getattr(self.model.config, "model_type", "")) != "qwen3_5":
            raise ValueError(
                f"Qwen3.5 interface received model_type={self.model.config.model_type!r}"
            )
        # alin qwen3.5 with qwen2.5
        self.model.config.hidden_size = self.model.config.text_config.hidden_size

    def forward(
        self,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        """
        Forward pass delegating to underlying Qwen3.5-VL backbone.
        """

        with torch.autocast(
            "cuda",
            dtype=self.compute_dtype,
            enabled=torch.cuda.is_available()
            and self.compute_dtype in (torch.float16, torch.bfloat16),
        ):
            outputs = self.model(
                **kwargs,
            )

        return outputs

    @property
    def tokenizer(self):
        return self.processor.tokenizer

    def _build_chat_messages(
        self, prompt, *, images=(), solution=None, system_prompt=None
    ):
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        content = [{"type": "image", "image": image} for image in images]
        content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": content})
        if solution is not None:
            messages.append(
                {"role": "assistant", "content": [{"type": "text", "text": solution}]}
            )
        return messages

    def _apply_chat_template(self, messages, **kwargs):
        if self.chat_template is not None:
            kwargs["chat_template"] = self.chat_template
        qwenvl_config = (
            self.config.framework.get("qwenvl", {}) if self.config is not None else {}
        )
        enable_thinking = qwenvl_config.get("enable_thinking", self.enable_thinking)
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        return self.processor.apply_chat_template(messages, **kwargs)

    prompt_cache_dynamic_padding = True

    def make_prompt_preparer(self):
        qwenvl_config = (
            self.config.framework.get("qwenvl", {}) if self.config is not None else {}
        )
        return QwenPromptPreparer(
            copy(self.processor),
            self.tokenizer_max_length,
            self.system_prompt,
            self.chat_template,
            self.add_generation_prompt,
            self.feature_selection,
            qwenvl_config.get("enable_thinking", self.enable_thinking),
        )

    def encode_prompt_inputs(self, model_inputs, selected, device="cuda"):
        target = torch.device(device)
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        # The runtime owns the resident model. Retain explicit device migration
        # for standalone encoding, without reapplying every module each batch.
        if next(self.model.parameters()).device != target:
            self.model.to(device=target)
        model_inputs = {k: v.to(target) for k, v in model_inputs.items()}
        hidden = self(
            **model_inputs,
            output_hidden_states=True,
            use_cache=False,
            logits_to_keep=1,
        ).hidden_states[-1]
        return self._select_condition_features(hidden, selected.to(target))

    @staticmethod
    def _select_condition_features(hidden, selected):
        """Pack the same selected user/suffix tokens for encoding and generation."""
        lengths = selected.sum(1)
        width = int(lengths.max())
        mask = torch.arange(width, device=hidden.device)[None] < lengths[:, None]
        embeddings = hidden.new_zeros((hidden.shape[0], width, hidden.shape[-1]))
        embeddings[mask] = hidden[selected]
        return embeddings, mask
