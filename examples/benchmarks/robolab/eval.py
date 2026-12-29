# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from deploy.client import Client

from scripts.evaluation.results import Results
from scripts.evaluation.worker import stop
from .policy import validate


def run_simulator(settings, idle_timeout):
    # Kit can hang or even return zero while unwinding an exception.
    status = Path(settings["output"]) / "status"
    status.write_text("starting")
    command = [sys.executable, "-u", "-m", "examples.benchmarks.robolab.simulator", json.dumps(settings)]
    proc = subprocess.Popen(command, start_new_session=True)
    # Launcher cancellation must also unwind this worker's separate Kit session.
    handler = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        previous = "starting"
        deadline = time.monotonic() + idle_timeout
        while True:
            code = proc.poll()
            state = status.read_text()
            if state.startswith("failed"):
                raise RuntimeError(state)
            if code is not None:
                if code or state != "completed":
                    raise RuntimeError(f"RoboLab exited with code {code} at {state}")
                return
            if state and state != previous:
                previous = state
                deadline = time.monotonic() + idle_timeout
            if time.monotonic() >= deadline:
                raise TimeoutError(f"No RoboLab progress for {idle_timeout}s at {state}")
            time.sleep(1)
    finally:
        signal.signal(signal.SIGTERM, handler)
        stop([proc])


def run_task(task, args, video):
    count = args.episodes or 10
    idle_timeout = int(os.getenv("HWM_ROBOLAB_IDLE_TIMEOUT", "1800"))
    if idle_timeout <= 0:
        raise ValueError("HWM_ROBOLAB_IDLE_TIMEOUT must be positive")
    for attempt in range(3):
        output = args.output / "official" / task / str(attempt)
        output.mkdir(parents=True)
        settings = dict(task=task, episodes=count, video=video, output=str(output), server=args.server,
                        device=args.device, gpu_uuid=args.gpu_uuid, seed=args.seed, model_seed=args.model_seed)
        try:
            run_simulator(settings, idle_timeout)
            rows = [json.loads(line) for line in (output / "episode_results.jsonl").read_text().splitlines()]
            if [r["episode"] for r in rows] != list(range(count)) or any(
                r["task_name"] != task or type(r["success"]) is not bool or r["episode_step"] <= 0 for r in rows
            ):
                raise ValueError(f"Incomplete RoboLab results in {output}")
            return rows
        except (RuntimeError, OSError, ValueError, KeyError) as error:
            if attempt == 2:
                raise
            print(f"Retrying {task} ({attempt + 1}/2): {error}", flush=True)


def run_shard(args, shard):
    available = json.loads((Path(__file__).parent / "assets/tasks.json").read_text())
    tasks = args.task or available
    if not set(tasks) <= set(available):
        raise ValueError("Use --task with RoboLab benchmark names from tasks.json or omit it for all tasks")
    video = os.getenv("HWM_ROBOLAB_VIDEO", "none")
    if video not in ("none", "sensor", "viewport", "all"):
        raise ValueError("HWM_ROBOLAB_VIDEO must be none, sensor, viewport or all")
    with Client(args.server) as client:
        validate(client.interface)
    with Results(args.output, args.benchmark) as results:
        for task in shard.select(tasks):
            for row in run_task(task, args, video):
                result = dict(task=task, suite=task, episode=row["episode"], success=row["success"],
                              steps=row["episode_step"], attributes=row["attributes"])
                if row.get("score") is not None:
                    result["score"] = row["score"]
                results.append(result)
