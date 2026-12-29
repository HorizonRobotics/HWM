# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any
import functools
import os
import tempfile
import xml.etree.ElementTree as ET
import gymnasium as gym
import numpy as np

from .policy import VIDEO_KEY_ORDER


class CausalH264ObservationWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.streams = {}

    def reset(self, **kwargs):
        self.streams.clear()
        return super().reset(**kwargs)

    def observation(self, observation):
        import av

        output = observation.copy()
        for key in VIDEO_KEY_ORDER:
            rgb = np.asarray(observation[key])
            if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
                raise ValueError(f"{key} must be an HWC uint8 RGB frame")
            if key not in self.streams:
                encoder = av.CodecContext.create("libx264", "w")
                encoder.height, encoder.width = rgb.shape[:2]
                encoder.time_base = Fraction(1, 20)
                encoder.framerate = Fraction(20, 1)
                encoder.pix_fmt = "yuv420p"
                encoder.thread_count = 1
                encoder.options = {"crf": "23", "tune": "zerolatency",
                                   "x264-params": "bframes=0:rc-lookahead=0:sync-lookahead=0"}
                decoder = av.CodecContext.create("h264", "r")
                decoder.thread_count = 1
                self.streams[key] = (encoder, decoder)
            encoder, decoder = self.streams[key]
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
            decoded = [f for packet in encoder.encode(frame) for f in decoder.decode(packet)]
            if len(decoded) != 1:
                raise RuntimeError(f"{key}: expected one decoded H.264 frame per control step")
            output[key] = decoded[0].to_ndarray(format="rgb24")
        return output


def install_writable_mjcf_patch() -> None:
    from robocasa.models.objects.objects import MJCFObject

    original_init = MJCFObject.__init__
    if getattr(original_init, "_hwm0_writable_mjcf_patch", False):
        return

    @functools.wraps(original_init)
    def writable_init(self: Any, *args: Any, **kwargs: Any) -> None:
        if "mjcf_path" in kwargs:
            source_path = Path(kwargs["mjcf_path"]).absolute()
            positional_index = None
        elif len(args) >= 2:
            source_path = Path(args[1]).absolute()
            positional_index = 1
        else:
            return original_init(self, *args, **kwargs)

        with tempfile.TemporaryDirectory(prefix="hwm_robocasa365_") as temp_dir:
            portable_path = Path(temp_dir) / source_path.name
            tree = ET.parse(source_path)
            for element in tree.iter():
                file_path = element.get("file")
                if file_path and not os.path.isabs(file_path):
                    element.set("file", str((source_path.parent / file_path).resolve()))
            tree.write(portable_path, encoding="utf-8")

            if positional_index is None:
                patched_kwargs = dict(kwargs)
                patched_kwargs["mjcf_path"] = str(portable_path)
                original_init(self, *args, **patched_kwargs)
            else:
                patched_args = list(args)
                patched_args[positional_index] = str(portable_path)
                original_init(self, *patched_args, **kwargs)
            self.mjcf_path = str(source_path)

    writable_init._hwm0_writable_mjcf_patch = True
    MJCFObject.__init__ = writable_init
