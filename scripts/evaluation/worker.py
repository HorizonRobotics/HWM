# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run one shard in the benchmark's simulator environment."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path

from .devices import egl_device


class Shard:
    def __init__(self, rank, count):
        if not 0 <= rank < count:
            raise ValueError(f"Invalid shard {rank}/{count}")
        self.offset, self.count = rank, count

    def indices(self, start, size):
        if size < 0:
            raise ValueError("Negative partition size")
        result = range(start + self.offset, start + size, self.count)
        self.offset = (self.offset - size) % self.count
        return result

    def select(self, items):
        for item in items:
            if self.indices(0, 1):
                yield item


def stop(processes):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for proc in processes:
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass
            except PermissionError:
                if proc.poll() is None:
                    proc.send_signal(sig)
        if sig == signal.SIGTERM:
            deadline = time.monotonic() + 8
            for proc in processes:
                try:
                    proc.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    pass
    for proc in processes:
        proc.wait()


def main():
    args = argparse.Namespace(**json.loads(sys.argv[1]))
    args.output, args.upstream = Path(args.output), Path(args.upstream)
    rank, count = map(int, sys.argv[2:4])
    if args.profile.get("renderer") in {"egl", "robosuite"}:
        if args.gpu_uuid:
            renderer = egl_device(args.gpu_uuid)
            os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
            if args.profile["renderer"] == "robosuite":
                os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
                import_module("robosuite.utils.binding_utils")
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(renderer)
            print(f"EGL device {renderer} on {args.gpu_uuid}", flush=True)
        else:
            os.environ.setdefault("MUJOCO_GL", "egl")
            os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", str(args.device))
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    if args.gpu_uuid:
        print(f"GPU {args.gpu_uuid}, device {args.device}, shard {rank}/{count}, server {args.server}", flush=True)
    import_module(args.env_module).run_shard(args, Shard(rank, count))


if __name__ == "__main__":
    main()
