# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn
import triton
import triton.language as tl
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding, Qwen3_5VisionRotaryEmbedding

from .sequence_packing import PackedSequence


@triton.jit
def _gated_rms_norm_kernel(x, gate, scale, out, rows, width: tl.constexpr, eps: tl.constexpr,
                           block: tl.constexpr):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    col = tl.arange(0, block)
    idx = row[:, None] * width + col[None, :]
    valid = (row[:, None] < rows) & (col[None, :] < width)
    values = tl.load(x + idx, mask=valid, other=0).to(tl.float32)
    variance = tl.sum(values * values, axis=1) / width
    normalized = values * (1.0 / tl.sqrt(variance + eps))[:, None]
    z = tl.load(gate + idx, mask=valid, other=0).to(tl.float32)
    weight = tl.load(scale + col, mask=col < width, other=0).to(tl.float32)
    tl.store(out + idx, normalized * weight[None, :] * z * tl.sigmoid(z), mask=valid)


class GatedRMSNorm(nn.Module):
    """Preserve the released encoder's FP32 reduction order before BF16 rounding."""

    def __init__(self, weight, eps):
        super().__init__()
        self.weight = weight
        self.eps = eps

    def forward(self, x, gate):
        x = x.contiguous()
        out = torch.empty_like(x)
        width = x.shape[-1]
        rows = x.numel() // width
        _gated_rms_norm_kernel[(triton.cdiv(rows, 32),)](
            x, gate.contiguous(), self.weight, out, rows, width, self.eps, triton.next_power_of_2(width), num_warps=4,
        )
        return out


def reset_rope(model):
    """Rebuild Qwen RoPE in FP32 after the final BF16 cast, including DeepSpeed's."""
    for module in model.modules():
        # Match the original CPU initialization before moving frequencies to the device.
        if isinstance(module, Qwen3_5TextRotaryEmbedding):
            reference = Qwen3_5TextRotaryEmbedding(module.config, device="cpu")
        elif isinstance(module, Qwen3_5VisionRotaryEmbedding):
            with torch.device("cpu"):
                reference = Qwen3_5VisionRotaryEmbedding(module.dim, module.theta)
        else:
            continue
        for name, value in reference.named_buffers(recurse=False):
            setattr(module, name, value.to(module.inv_freq.device))


def task_prompt(text, defaults, sample):
    task = sample["lang"].strip().rstrip(". ")
    if not task:
        raise ValueError("Missing task instruction")
    if text.get("sample_robot_embodiment") and "robot_embodiment" in sample:
        defaults = {**defaults, "robot_embodiment": sample["robot_embodiment"]}
    return text["user_prompt_template"].format(**defaults) + text["optional_separator"] + "Task instruction: " + task + "."


class QwenEncoder(nn.Module):
    """Frozen multimodal context for both the video and action branches."""

    def __init__(self, vlm, config, *, training_kernels):
        super().__init__()
        self.cfg = config
        explicit = not training_kernels and config.get("inference_numerics") == "explicit"
        planner_training = training_kernels and "planner" in config
        self.qwen = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(vlm), attn_implementation="flash_attention_2" if explicit or planner_training else "sdpa",
            dtype=torch.bfloat16, local_files_only=True,
        )
        if not training_kernels and not explicit:
            for layer in self.qwen.model.language_model.layers:
                attention = getattr(layer, "linear_attn", None)
                if attention is not None:
                    attention.norm = GatedRMSNorm(attention.norm.weight, attention.layer_norm_epsilon)
        self.processor = AutoProcessor.from_pretrained(str(vlm), local_files_only=True)
        self.processor.tokenizer.padding_side = "left" if planner_training else "right"

        self.system = {"role": "system", "content": config["text"]["system_prompt"]}
        marker = "__CHAT_CONTENT_BOUNDARY__"
        marked = self._render([self.system, {"role": "user", "content": [{"type": "text", "text": marker}]}])
        self.prefix, found, _ = marked.partition(marker)
        if not found:
            raise ValueError("Incompatible frozen tokenizer chat template")

    def _render(self, messages):
        return self.processor.apply_chat_template(
            messages, add_generation_prompt=False, enable_thinking=False, tokenize=False,
        )

    def _prompt(self, sample, subtask):
        text = self.cfg["text"]
        user = task_prompt(text, self.cfg["sample_defaults"], sample)
        assistant = text["assistant_prompt_template"]
        if subtask is not None:
            subtask = subtask.strip().rstrip(". ")
            if subtask and subtask.lower() not in {"none", "null", "nan", "n/a"}:
                assistant += text["optional_separator"] + "Subtask: " + subtask + "."
        chat = self._render([
            self.system,
            {"role": "user", "content": [
                {"type": "text", "text": text["observation_prompt"]},
                {"type": "image"}, {"type": "text", "text": user},
            ]},
            {"role": "assistant", "content": [{"type": "text", "text": assistant}]},
        ])
        if not chat.startswith(self.prefix):
            raise ValueError("Incompatible frozen tokenizer chat template")
        return chat

    def _tokenize(self, examples, pixels, subtasks):
        text = self.cfg["text"]
        chats = [self._prompt(sample, None if subtasks is None else subtasks[i]) for i, sample in enumerate(examples)]
        inputs = self.processor(text=chats, images=pixels, padding=True, truncation=False, return_tensors="pt",
                                return_offsets_mapping=True, images_kwargs={"max_pixels": text["max_pixels"], "do_resize": True})
        if inputs["input_ids"].shape[1] > text["tokenizer_max_len"]:
            raise ValueError("Instruction exceeds the checkpoint context window")
        valid = inputs["attention_mask"].bool()
        content = valid & (inputs.pop("offset_mapping")[..., 1] > len(self.prefix))
        if not content.any(1).all():
            raise ValueError("No instruction tokens")
        keep = valid & (torch.arange(valid.shape[1])[None] >= content.long().argmax(1)[:, None])
        return inputs, keep

    def forward(self, examples, pixels, device, *, subtasks=None, packing=None):
        inputs, keep = self._tokenize(examples, pixels, subtasks)
        keep = keep.to(device)
        values = {k: v.to(device) for k, v in inputs.items()}
        if packing is not None:
            layout = PackedSequence(inputs["attention_mask"].bool(), device, packing["context_length"], packing["overflow_multiple"])
            hidden = layout.encode(self.qwen.model, values)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = self.qwen(**values, output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states[-1]
        lengths = keep.sum(1)
        valid = torch.arange(int(lengths.max()), device=device)[None] < lengths[:, None]
        result = hidden.new_zeros((*valid.shape, hidden.shape[-1]))
        result[valid] = hidden[keep]
        return result.to(torch.bfloat16), valid
