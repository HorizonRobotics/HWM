# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pack independent Qwen3.5 training sequences after multimodal embedding."""

import torch
from packaging.version import Version
from torch.nn import functional as F
from transformers import __version__ as transformers_version


class PackedSequence:
    """Map left-padded rows to one decoder stream and back to the original batch."""

    def __init__(self, mask, device, length, overflow_multiple):
        if any(type(n) is not int or n <= 0 for n in (length, overflow_multiple)):
            raise ValueError("Packing length and overflow multiple must be positive integers")
        self.batch, self.width = mask.shape
        lengths = mask.long().sum(1)
        valid = torch.arange(self.width)[None] >= self.width - lengths[:, None]
        if not self.batch or (lengths <= 0).any() or not torch.equal(mask, valid):
            raise ValueError("Sequence packing requires nonempty, left-padded rows")
        total = int(lengths.sum())
        if total > length:
            length = ((total + overflow_multiple - 1) // overflow_multiple) * overflow_multiple
        if length >= 2**31:
            raise ValueError("Packed length exceeds FlashAttention's int32 limit")

        self.indices = valid.flatten().nonzero().flatten().to(device)
        self.padding = length - total
        self.max_length = int(lengths.max())
        # Keep the unused tail out of real sequences and bound its attention cost.
        chunk = min(128, self.max_length)
        tail = [min(chunk, self.padding - i) for i in range(0, self.padding, chunk)]
        sizes = torch.cat((lengths, lengths.new_tensor(tail)))
        boundaries = F.pad(sizes.cumsum(0), (1, 0))
        ids = torch.repeat_interleave(torch.arange(len(sizes)), sizes)
        self.cu_seqlens = boundaries.to(device, torch.int32)
        self.seq_idx = ids[None].to(device, torch.int32)
        self.text_positions = (torch.arange(length) - boundaries[ids]).view(1, 1, -1).to(device)

    def columns(self, columns):
        """Convert one token per row (the pre-answer colon) to packed indices."""
        return self.cu_seqlens[1:self.batch + 1].long() - self.width + columns

    def _pack(self, x):
        values = x.flatten(0, 1).index_select(0, self.indices)
        return F.pad(values, (0, 0, 0, self.padding)).unsqueeze(0)

    def _prepare(self, module, args, kwargs):
        if args or kwargs.get("use_cache") or kwargs.get("past_key_values") is not None:
            raise ValueError("Packing only supports uncached training")
        positions = kwargs["position_ids"]
        if positions.ndim == 2:
            positions = positions.expand(3, -1, -1)
        if positions.shape not in ((3, self.batch, self.width), (4, self.batch, self.width)):
            raise ValueError("Expected per-sample Qwen multimodal positions")
        # Reset the text clock at each boundary, preserving the original T/H/W planes.
        rope = self._pack(positions[-3:].permute(1, 2, 0)).permute(2, 0, 1)
        kwargs.update(
            inputs_embeds=self._pack(kwargs["inputs_embeds"]),
            position_ids=torch.cat((self.text_positions, rope)),
            # A dense mask would override FA2 boundaries. FLA and the causal
            # convolution also need explicit resets to avoid cross-sample state.
            attention_mask={"full_attention": None, "linear_attention": None},
            cu_seq_lens_q=self.cu_seqlens, cu_seq_lens_k=self.cu_seqlens,
            max_length_q=self.max_length, max_length_k=self.max_length, seq_idx=self.seq_idx,
        )
        return args, kwargs

    def encode(self, backbone, inputs):
        decoder = backbone.language_model
        if Version(transformers_version) < Version("5.14") or decoder.config._attn_implementation != "flash_attention_2":
            raise RuntimeError("Qwen3.5 packing requires transformers >= 5.14 and FlashAttention 2")
        for layer in decoder.layers:
            linear = getattr(layer, "linear_attn", None)
            if linear is None:
                continue
            if (not getattr(linear.causal_conv1d_fn, "__module__", "").startswith("causal_conv1d")
                    or not getattr(linear.chunk_gated_delta_rule, "__module__", "").startswith("fla.")):
                raise RuntimeError("Sequence packing requires native causal-conv1d and FLA kernels")
        with decoder.register_forward_pre_hook(self._prepare, with_kwargs=True):
            hidden = backbone(**inputs, use_cache=False, return_dict=True).last_hidden_state
        if hidden.shape[:2] != self.seq_idx.shape:
            raise RuntimeError("Qwen did not return the expected packed sequence")
        # Drop dummy segments and restore row boundaries before the next-token shift.
        restored = hidden.new_zeros((self.batch * self.width, hidden.size(-1)))
        restored = restored.index_copy(0, self.indices, hidden[0, :self.indices.numel()])
        return restored.view(self.batch, self.width, -1)
