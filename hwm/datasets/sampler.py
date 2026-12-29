# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Distributed micro-batches over optimizer steps [first, end), including resume."""
import numpy as np
import torch
from torch.utils.data import BatchSampler


def shuffled_batches(dataset, first, end, rank, world):
    """Shuffle each epoch and fill batches across epoch boundaries."""
    batch = dataset.training["global_batch"]
    n = len(dataset)

    def indices():
        previous = None
        for position in range(first * batch + rank, end * batch, world):
            epoch, index = divmod(position, n)
            if previous != epoch:
                order = torch.randperm(n, generator=torch.Generator().manual_seed(dataset.seed + epoch))
                previous = epoch
            yield epoch * n + int(order[index])

    return BatchSampler(indices(), dataset.training["micro_batch"], drop_last=False)


def epoch_batches(dataset, first, end, rank, world):
    # Keep the last partial step in each epoch, including when accumulating gradients.
    batch, micro = dataset.training["global_batch"], dataset.training["micro_batch"]
    parts = batch // micro
    full, tail = divmod(len(dataset), batch)
    sizes = np.full(full * parts, micro)
    if tail:
        # Lend samples from the previous step so every rank gets a nonempty batch.
        # With single-sample batches, carry the step across the epoch boundary.
        borrow = max(parts - tail, 0) if full and micro > 1 else 0
        sizes[len(sizes)-parts:len(sizes)-parts+borrow] -= 1
        count = min(parts, tail + borrow)
        size, extra = divmod(tail + borrow, count)
        sizes = np.r_[sizes, size + (np.arange(count) < extra)]
    bounds = np.r_[0, sizes.cumsum()]
    previous = None
    for position in range(first * parts + rank, end * parts, world):
        epoch, i = divmod(position, len(sizes))
        if epoch != previous:
            order = np.random.default_rng([dataset.seed, epoch]).permutation(len(dataset))
            order += epoch * len(dataset)
            previous = epoch
        yield order[bounds[i]:bounds[i+1]].tolist()
