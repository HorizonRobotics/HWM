# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Save and resume DeepSpeed training with per-rank EMA and RNG state."""

import random

import numpy as np
import torch
import torch.distributed as dist


def save_checkpoint(folder, engine, ema, step, signature):
    """Publish latest only after every rank has written its EMA and RNG state."""
    rank = dist.get_rank()
    tag = f"step_{step:06d}"
    engine.save_checkpoint(
        str(folder), tag=tag, client_state=dict(step=step, signature=signature), save_latest=False,
    )
    local = dict(
        ema=ema.state_dict() if ema is not None else None, torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(engine.device),
        numpy=np.random.get_state(), python=random.getstate(),
    )
    torch.save(local, folder / tag / f"ema_rng_{rank}.pt")
    dist.barrier()
    if rank == 0:
        marker = folder / "latest.tmp"
        marker.write_text(tag)
        marker.replace(folder / "latest")


def load_checkpoint(folder, engine, ema, signature):
    rank = dist.get_rank()
    tag = (folder / "latest").read_text().strip()
    loaded, state = engine.load_checkpoint(str(folder), tag=tag)
    if not loaded:
        raise RuntimeError(f"Could not load checkpoint {folder / tag}")
    saved = state["signature"]
    if saved.get("components") != signature["components"]:
        raise ValueError("Checkpoint has missing or different frozen VAE/text encoder sources")
    if saved != signature:
        raise ValueError("Checkpoint does not match training settings, policy, dataset or world size")
    local = torch.load(folder / tag / f"ema_rng_{rank}.pt", map_location="cpu", weights_only=False)
    if ema is not None:
        ema.load_state_dict(local["ema"])
    torch.set_rng_state(local["torch"])
    torch.cuda.set_rng_state(local["cuda"], engine.device)
    np.random.set_state(local["numpy"])
    random.setstate(local["python"])
    return state["step"]
