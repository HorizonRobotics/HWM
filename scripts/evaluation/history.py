# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build model requests from full-rate or pre-sampled camera observations."""

import hashlib
from collections import deque

import numpy as np

from hwm.utils.processing import resize_with_padding


class History:
    def __init__(self, interface):
        self.interface = interface
        self.frames = deque(maxlen=interface.history_stride * interface.history_frames + 1)

    def add(self, primary):
        if self.interface.history_frames:
            self.frames.append(resize_with_padding(primary))

    def request(self, images, instruction, state, tick, seed, *, camera=None):
        shifts = self.interface.history_offsets
        offsets = [v for v in shifts if -v < len(self.frames)]
        past = [self.frames[v - 1] for v in offsets]
        return make_request(images, instruction, state, tick, seed, past, offsets,
                            self.interface, camera=camera)


def make_request(images, instruction, state, tick, seed, past, offsets, interface, *, camera=None):
    """Convert control-clock history to the common model request format."""
    noise = {}
    if seed is not None:
        digest = hashlib.blake2b(f"{seed}/{tick}".encode(), digest_size=8).digest()
        noise["noise_seed"] = int.from_bytes(digest, "big")
    return {
        "image": [np.ascontiguousarray(x, dtype=np.uint8) for x in images],
        "lang": str(instruction),
        "state": np.asarray(state, dtype=np.float32),
        "memory_images": past,
        "memory_frame_offsets": [interface.model_tick(v) for v in offsets],
        "memory_control_step": interface.model_tick(tick),
        **noise,
        **({"camera": camera} if camera is not None else {}),
    }


class SampledHistory:
    def __init__(self, interface):
        self.interface = interface
        self.images = {}

    def request(self, images, instruction, state, tick, seed):
        if tick < 0 or tick % self.interface.history_stride:
            raise ValueError("Observation is off the model history grid")
        offsets = [v for v in self.interface.history_offsets if tick + v >= 0]
        past = [tick + v for v in offsets]
        if any(index not in self.images for index in past):
            raise ValueError("Missing camera observations on the model history grid")
        history = [self.images[index] for index in past]
        self.images[tick] = resize_with_padding(images[0])
        cutoff = tick - self.interface.history_frames * self.interface.history_stride
        self.images = {index: frame for index, frame in self.images.items() if index > cutoff}
        return make_request(images, instruction, state, tick, seed, history, offsets, self.interface)
