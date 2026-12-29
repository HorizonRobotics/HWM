# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""LIBERO-Pro single perturbations with published BDDL and initial states."""

from examples.benchmarks.libero.eval import run_shard as run_libero


HORIZONS = {
    f"libero_{suite}_{variant}": steps
    for suite, steps in (("spatial", 220), ("object", 280), ("goal", 300), ("10", 520))
    for variant in ("swap", "object", "lan", "task")
}


def run_shard(args, shard):
    # The filename describes the original task, not the perturbed instruction.
    run_libero(args, shard, HORIZONS, dict.fromkeys(HORIZONS, 10), use_scene_instruction=True)
