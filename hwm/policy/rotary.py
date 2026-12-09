from __future__ import annotations

import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding, Qwen3_5VisionRotaryEmbedding


def _fresh_buffers(module, device):
    with torch.device(device):
        if isinstance(module, Qwen3_5TextRotaryEmbedding):
            reference = Qwen3_5TextRotaryEmbedding(module.config, device=device)
        else:
            reference = Qwen3_5VisionRotaryEmbedding(module.dim, module.theta)
    return reference._buffers


class _FP32RotaryBuffers:
    def _apply(self, fn, recurse=True):
        original = {name: value for name, value in self._buffers.items() if value is not None}
        result = super()._apply(fn, recurse=recurse)
        fresh = None
        for name, value in original.items():
            destination = self._buffers[name].device
            if value.is_meta and destination.type != "meta":
                if fresh is None:
                    fresh = _fresh_buffers(self, destination)
                self._buffers[name] = fresh[name]
            else:
                self._buffers[name] = value.to(device=destination, dtype=torch.float32)
        return result


class FP32Qwen35TextRotaryEmbedding(_FP32RotaryBuffers, Qwen3_5TextRotaryEmbedding):
    pass


class FP32Qwen35VisionRotaryEmbedding(_FP32RotaryBuffers, Qwen3_5VisionRotaryEmbedding):
    pass


def protect_qwen35_rope(model: torch.nn.Module) -> int:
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
        if any(value is not None and value.dtype != torch.float32 for value in module._buffers.values()):
            fresh = _fresh_buffers(module, module.inv_freq.device)
            for name in module._buffers:
                if name in fresh:
                    module._buffers[name] = fresh[name]
        module.__class__ = protected_type
        count += 1
    return count
