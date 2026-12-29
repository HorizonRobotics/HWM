# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command-line options shared by prediction, serving and evaluation."""

import argparse


def add_model_args(parser, *, required=True, model_options=("robot", "arms")):
    parser.add_argument("--model", required=required, help="Hugging Face repo ID or local HWM-0 directory")
    parser.set_defaults(robot=None, arms=None)
    if not model_options:
        return
    group = parser.add_mutually_exclusive_group()
    if "robot" in model_options:
        group.add_argument("--robot", help="Bench2Dex embodiment")
    if "arms" in model_options:
        group.add_argument("--arms", choices=("right", "both"), help="DexJoCo task arm layout")


def batch_size(value):
    size = int(value)
    if not 1 <= size <= 32:
        raise argparse.ArgumentTypeError("must be in 1..32")
    return size
