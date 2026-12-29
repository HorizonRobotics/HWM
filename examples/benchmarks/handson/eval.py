# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bridge HWM to the official HandsOn OpenPI transport and handson-eval-v1 suite."""
import hashlib
from pathlib import Path
import subprocess
import sys
from threading import Thread

from websockets.sync.server import serve

from deploy.client import Client

from scripts.evaluation.results import Results
from .aperture import ROOT
from .policy import HandsOnPolicy


def run_shard(args, shard):
    from handson.evaluation import leaderboard as lb
    from handson.evaluation.suite import _defaults

    from openpi_client import msgpack_numpy

    plans = lb.manifest("multi_task")
    if set(args.task) - {p["task"] for p in plans}:
        raise ValueError("Unknown HandsOn multi-task suite task")
    selected = [plan for plan in plans if not args.task or plan["task"] in args.task]
    selected = list(shard.select(selected))
    with Results(args.output, args.benchmark) as results:
        if not selected:
            return
        with Client(args.server) as probe:
            HandsOnPolicy(probe, args.model_seed)
            config = probe.interface.config
        sha = config.get("checkpoint_sha256")
        if not sha:
            raise ValueError("Missing or invalid HandsOn model checksum (checkpoint_sha256)")
        metadata = dict(checkpoint=f"sha256:{sha}", action_dim=52, action_horizon=30, input_protocol="openpi_websocket",
                        calibration_sha256=hashlib.sha256((ROOT / "camera.json").read_bytes()).hexdigest(),
                        adapter_sha256=hashlib.sha256(Path(__file__).with_name("policy.py").read_bytes()).hexdigest(),
                        history_frames_internal=config["history"]["frames"])

        def handle(socket):
            with Client(args.server) as client:
                policy = HandsOnPolicy(client, args.model_seed)
                socket.send(msgpack_numpy.packb(metadata))
                for packet in socket:
                    try:
                        socket.send(msgpack_numpy.packb({"actions": policy.predict(msgpack_numpy.unpackb(packet))}))
                    except Exception as exc:
                        socket.send(f"HandsOn HWM inference failed: {exc}")
                        raise

        official = args.output / "official"
        with serve(handle, "127.0.0.1", 0, max_size=16 * 1024**2, compression=None) as bridge:
            thread = Thread(target=bridge.serve_forever, daemon=True)
            thread.start()
            try:
                port = bridge.socket.getsockname()[1]
                gpu = args.gpu_uuid or str(args.device)
                subprocess.run([sys.executable, "-m", "handson.evaluation.suite", "run", "--track", "multi_task",
                                "--output", str(official), "--tasks", ",".join(p["task"] for p in selected),
                                "--gpus", gpu, "--",
                                "--host", "127.0.0.1", "--port", str(port), "--action-horizon", "30",
                                "--render-stride", "30"], cwd=args.upstream, check=True)
            finally:
                bridge.shutdown()
                thread.join()
        for plan in selected:
            for row in lb.collect_task([official], plan, _defaults([official])):
                if row["status"] == lb.SKIPPED:
                    continue
                if row["status"] != "scored":
                    raise RuntimeError(f"HandsOn suite didn't score {plan['task']}: {row}")
                results.append(dict(task=plan["task"], suite=plan["suite"], seed=row["seed"], success=row["success"]))
