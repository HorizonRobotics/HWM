# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run official Mind2Act specs with a local XPolicyLab bridge to hwm-serve."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from deploy.client import Client

from scripts.evaluation.results import Results


def bridge_config(client, camera, chain, xpolicy):
    from mind2act_eval.adapters.xpolicylab.pin import PROTOCOL_VERSION, load_xpolicy

    _, server, config = load_xpolicy(xpolicy)
    interface = client.interface.config
    sha = interface.get("checkpoint_sha256")
    if not sha:
        raise ValueError("Missing or invalid Mind2Act model checksum (checkpoint_sha256)")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True).strip()
    identity = {
        "model": "HWM", "source_commit": commit, "protocol_version": PROTOCOL_VERSION,
        "checkpoint_sha256": sha, "action_horizon": 30,
        "stats_sha256": hashlib.sha256(json.dumps(interface["state"]["affine"], sort_keys=True).encode()).hexdigest(),
        "config_sha256": hashlib.sha256(
            json.dumps([interface, camera.tolist(), hashlib.sha256(chain.read_bytes()).hexdigest()], sort_keys=True).encode()
        ).hexdigest(),
    }
    return server, config, identity


async def evaluate_spec(args, client, spec, location, assets, xpolicy):
    from .policy import Mind2ActPolicy
    from .scene_geometry import Geometry, read_geometry

    item = json.loads(spec.read_text())
    camera = read_geometry(item, assets, args.upstream)
    chain = Path(__file__).parent / "assets/x5-link6.json"
    server, config, identity = bridge_config(client, camera, chain, xpolicy)
    policy = Mind2ActPolicy(client, Geometry(chain, camera), identity, f"{args.model_seed}/{spec}")
    bridge = server(model=policy, config=config(host="127.0.0.1", port=0))
    await bridge.start()
    try:
        gpu = args.device
        if args.gpu_uuid:
            gpu = int(subprocess.check_output(
                ["nvidia-smi", "-i", args.gpu_uuid, "--query-gpu=index", "--format=csv,noheader"], text=True
            ))
        path = location / "e2e.json"
        path.write_text(json.dumps(dict(transport="xpolicy-rpc", url=bridge.url,
                                        expected_identity=identity, source_root=str(xpolicy)), indent=2) + "\n")
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "mind2act_eval.cli", "run", "--e2e",
            "--spec", str(spec), "--asset-root", str(assets), "--config", str(path),
            "--gpu", str(gpu), "--output-root", str(location / "results"), cwd=args.upstream,
        )
        status = await process.wait()
        if status:
            raise RuntimeError(f"Mind2Act official evaluator exited with {status} for {spec}")
    finally:
        await bridge.stop()
    paths = list((location / "results").glob("episode-*/result.json"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one Mind2Act official result for {spec}, found {len(paths)}")
    result = json.loads(paths[0].read_text())
    score = result.get("score")
    if score is None:
        raise RuntimeError(f"Mind2Act didn't score {spec}: {result.get('status')}")
    success = result.get("score_components", {}).get("task_success", score == 100)
    return dict(task=item["task_id"], episode=spec.stem, success=bool(success), score=float(score),
                result=str(paths[0].relative_to(args.output)))


def run_shard(args, shard):
    assets = Path(os.environ["MIND2ACT_ASSETS"]).resolve(strict=True)
    xpolicy = Path(os.environ["MIND2ACT_XPOLICYLAB"]).resolve(strict=True)
    specs = [Path(spec).resolve(strict=True) for spec in args.task]
    with Client(args.server) as client, Results(args.output, args.benchmark) as results:
        for index, spec in shard.select(enumerate(specs)):
            location = args.output / f"case-{index:05d}"
            location.mkdir()
            results.append(asyncio.run(evaluate_spec(args, client, spec, location, assets, xpolicy)))
