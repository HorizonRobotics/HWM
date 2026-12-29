# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from importlib.util import module_from_spec, spec_from_file_location

import yaml

from deploy.client import Client

from scripts.evaluation.results import Results
from .policy import PolicyClient


TASK_CONFIGS = {"clean": "demo_clean", "random": "demo_randomized"}


def bind_renderer(uuid):
    import sapien.core as sdk

    bus = subprocess.check_output(
        ["nvidia-smi", "-i", uuid, "--query-gpu=pci.bus_id", "--format=csv,noheader"], text=True
    ).strip()
    domain, address = bus.lower().split(":", 1)
    device = sdk.Device(f"pci:{int(domain, 16):04x}:{address}")
    if not device.can_render():
        raise RuntimeError(f"SAPIEN cannot render on {uuid} ({bus})")

    class Renderer(sdk.SapienRenderer):
        def __init__(self):
            sdk.pysapien.render.SapienRenderer.__init__(self, device)

    class Engine(sdk.Engine):
        def create_scene(self, config):
            sdk.physx.set_scene_config(config)
            return sdk.Scene([sdk.physx.PhysxCpuSystem(), sdk.render.RenderSystem(device)])

    sdk.Engine, sdk.SapienRenderer = Engine, Renderer


def run_shard(args, shard):
    # Import HWM's scripts package before entering RoboTwin, which also has
    # a scripts package and reads assets relative to its working directory.
    os.chdir(args.upstream)
    tasks = args.task or yaml.safe_load((args.upstream / "env_cfg/eval/all_tasks.yml").read_text())["tasks"]
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Expected a nonempty list of distinct RoboTwin tasks")
    suites = args.suite or ["clean"]
    if not set(suites) <= TASK_CONFIGS.keys():
        raise ValueError("RoboTwin suites are clean and random")
    if args.gpu_uuid:
        bind_renderer(args.gpu_uuid)
    source = args.upstream / "scripts" / "eval_policy_xpolicylab.py"
    spec = spec_from_file_location("hwm_robotwin_runner", source)
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    n = args.episodes or 100
    with Client(args.server) as client, Results(args.output, args.benchmark) as results:
        policy = PolicyClient(client, args.model_seed)
        create_env = runner.class_decorator

        def make_env(task):
            policy.episodes.clear()
            policy.env = create_env(task)
            return policy.env

        runner.class_decorator = make_env
        runner.build_policy_client = lambda _: policy
        runner.build_eval_save_dir = lambda task, policy, config, name, stamp: (
            args.output / "official" / task / config / stamp
        )
        for suite in suites:
            for task in shard.select(tasks):
                if not task.isidentifier() or not (args.upstream / "envs" / f"{task}.py").is_file():
                    raise ValueError(f"Unknown RoboTwin task: {task}")
                config = TASK_CONFIGS[suite]
                runner.main(dict(task_name=task, policy_name="hwm", task_config=config, seed=args.seed,
                                 test_num=n, device_id=str(args.device), action_type="joint",
                                 frequency=client.interface.config["control_hz"]))
                found = list((args.output / "official" / task / config).glob("*/_result.txt"))
                if len(found) != 1:
                    raise RuntimeError(f"Expected one official RoboTwin result for {task}/{suite}")
                rate = float(found[0].read_text(encoding="utf-8").strip().splitlines()[-1])
                successes = sum(success for _, success in policy.episodes.values())
                if set(policy.episodes) != set(range(n)) or successes / n != rate:
                    raise ValueError(f"Episode results disagree with the official result for {task}/{suite}")
                for episode in range(n):
                    seed, success = policy.episodes[episode]
                    results.append(dict(task=task, suite=suite, episode=episode, seed=seed, success=success))
                results.tasks.append(dict(task=task, suite=suite, seed=args.seed, episodes=n, successes=successes,
                                    success_rate=rate, result=found[0].relative_to(args.output).as_posix()))

    # Vulkan threads can segfault during interpreter teardown. Only bypass it in
    # the dedicated worker, after the client is closed and all results are saved.
    main = getattr(sys.modules["__main__"], "__spec__", None)
    if main and main.name == "scripts.evaluation.worker":
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
