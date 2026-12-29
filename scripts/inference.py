# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Predict a full action chunk for the first observation of an episode."""

import argparse
from pathlib import Path

import numpy as np

from deploy.cli import add_model_args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument("--images", type=Path, nargs="+", required=True, help="Primary view followed by wrist views")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--state", type=Path, help="Unnormalized state vector (.npy) in the model's state format")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path, required=True, help="Output action array (.npy)")
    args = parser.parse_args()

    from PIL import Image

    from hwm import HWM0Pipeline

    if args.output.suffix != ".npy":
        parser.error("--output must end in .npy")
    images = []
    for path in args.images:
        with Image.open(path) as image:
            images.append(np.asarray(image.convert("RGB")))
    state = np.load(args.state, allow_pickle=False) if args.state else []

    pipeline = HWM0Pipeline.from_pretrained(args.model, robot=args.robot, arms=args.arms)
    interface = pipeline.interface.config
    if len(images) != interface["cameras"]:
        parser.error(f"Expected {interface['cameras']} images")
    if args.state is None and interface["state"]["size"]:
        parser.error("--state is required for this model")
    seed = args.seed if args.seed is not None else pipeline.config["model"].get("noise_seed", 42)
    observation = dict(image=images, state=state, lang=args.instruction, noise_seed=seed,
                       memory_images=[], memory_frame_offsets=[], memory_control_step=0)

    actions, = pipeline.predict([observation])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, actions)
    print(f"Saved {actions.shape} actions to {args.output}")


if __name__ == "__main__":
    main()
