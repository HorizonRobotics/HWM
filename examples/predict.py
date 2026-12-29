# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Predict one full action chunk, locally or via a policy server."""
import argparse

import numpy as np

from hwm.utils.model_io import MIDTRAIN


def observation():
    """Synthetic two-camera LIBERO observation in the mid-training model's EEF20 format."""
    front = np.full((256, 256, 3), 128, dtype=np.uint8)
    front[112:144, 144:176] = (200, 30, 30)
    wrist = np.zeros_like(front)
    state = np.zeros(20, dtype=np.float32)
    # Single-arm poses occupy the second half: xyz, two rotation columns, gripper.
    state[10:] = [0.2, 0, 0.5, 1, 0, 0, 0, 1, 0, 1]
    return [front, wrist], "Pick up the red block.", state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--model", default=MIDTRAIN, help="Hugging Face repo ID or local directory")
    backend.add_argument("--server", help="WebSocket URL of a running policy")
    args = parser.parse_args()

    views, instruction, state = observation()
    obs = dict(image=views, lang=instruction, state=state, memory_images=[],
               memory_frame_offsets=[], memory_control_step=0, noise_seed=42)
    if args.server:
        from deploy.client import Client

        with Client(args.server) as client:
            actions, = client.predict([obs])
    else:
        from hwm import HWM0Pipeline

        pipeline = HWM0Pipeline.from_pretrained(args.model)
        actions, = pipeline.predict([obs])
    print(f"Actions: {actions.shape} {actions.dtype}")
    print("First action:", actions[0])


if __name__ == "__main__":
    main()
