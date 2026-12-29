# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from examples.benchmarks.libero.eval import run_shard as run_libero


COUNTS = {"libero_spatial": 2402, "libero_object": 2518, "libero_goal": 2591, "libero_10": 2519}


def run_shard(args, shard):
    return run_libero(args, shard, {name: 600 for name in COUNTS}, COUNTS, default_episodes=1)
