# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License (the "License"); see LICENSE.


import torch
from hwm.history import HistoryVideoBatch, collate_history_batch
from hwm.packing import HistoryLatents


@torch.no_grad()
def encode_history_context(
    backbone,
    examples,
    config,
    denominator,
    current_views,
    device,
    dtype,
    *,
    prepared: HistoryVideoBatch | None = None,
):
    """Encode the observed history into timestamped video latents."""
    if prepared is None:
        prepared = collate_history_batch(examples, config, current_views)
    if prepared.config != config or len(prepared.counts) != len(examples):
        raise ValueError(
            "Prepared history must match the model memory configuration and batch size"
        )
    positions = prepared.positions
    latents, times = [None] * len(examples), [None] * len(examples)
    for indices, pixels, source_times in prepared.chunks:
        # Preserve the original low-precision divide/subtract order, not the
        # target-video FP32 normalization lookup table. Only stage one chunk.
        rgb = (
            pixels.to(device=device, dtype=dtype)
            .permute(0, 4, 1, 2, 3)
            .div(127.5)
            .sub(1)
        )
        chunk_times = source_times.to(device=device) / denominator
        encoded = backbone.encode_video_latents(rgb, device=device)
        for local, index in enumerate(indices):
            selected = positions[index]
            representatives = [selected[0]] + [
                selected[i] for i in range(4, len(selected), 4)
            ]
            if encoded[local].shape != (
                backbone.video_dit.in_dim,
                len(representatives),
                16,
                20,
            ):
                raise ValueError(
                    "History VAE output does not match expected head/time layout"
                )
            latents[index] = encoded[local]
            times[index] = chunk_times[local]
    return HistoryLatents(latents, times)
