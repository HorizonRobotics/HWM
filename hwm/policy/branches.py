from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import torch


@dataclass
class MoTTokenLayout:
    groups: dict[str, torch.Tensor]
    frame_ids: torch.Tensor | None
    valid_mask: torch.Tensor


@dataclass(frozen=True)
class MoTExpertConditioning:
    layout: MoTTokenLayout
    payload: Any
    input_shape: tuple[int, ...]
    device: torch.device
    dtype: torch.dtype

    def validate_input(self, inputs: torch.Tensor) -> None:
        if tuple(inputs.shape) != self.input_shape:
            raise ValueError("Input shape must match the prepared conditioning layout.")
        if inputs.device != self.device or inputs.dtype != self.dtype:
            raise ValueError("Input device/dtype must match the prepared conditioning.")


@dataclass
class MoTExpertState:
    tokens: torch.Tensor
    layout: MoTTokenLayout
    payload: Any


@dataclass
class MoTBranchBinding:
    name: str
    expert: Any
    state: MoTExpertState


@dataclass
class MoTLayerIO:
    q: torch.Tensor | None
    k: torch.Tensor | None
    v: torch.Tensor | None
    residual: torch.Tensor
    payload: Any
    attention_output: torch.Tensor | None = None
    cross_k: torch.Tensor | None = None

    def __post_init__(self):
        qkv = (self.q, self.k, self.v)
        if self.attention_output is None:
            if any(value is None for value in qkv):
                raise ValueError("MoTLayerIO requires all Q/K/V or an attention_output")
        elif any(value is not None for value in qkv):
            raise ValueError("Q/K/V and attention_output are mutually exclusive")
