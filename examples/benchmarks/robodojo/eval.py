# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the official RoboDojo simulator with the ARX X5 policy."""

import json
import os
import shutil
import subprocess
import sys
import time
from types import ModuleType
from urllib.parse import urlsplit
from uuid import uuid4

from deploy.client import Client

from scripts.evaluation.devices import vulkan_device
from scripts.evaluation.history import History
from scripts.evaluation.results import Results
from .ik import IKGuard, guarded_solver
from .policy import CAMERAS, ENV_FROM_HEAD_CAMERA, control_chunk, encode_observation, rgb, validate


ENV_CONFIG = "arx_x5"


def run_shard(args, shard):
    if not args.task:
        names = subprocess.check_output(
            [sys.executable, "scripts/internal/task_inventory.py", "--only-runnable"],
            cwd=args.upstream, text=True,
        )
        args.task = names.split()
        if not args.task:
            raise ValueError("RoboDojo reported no runnable tasks")
    if not (args.upstream / "env_cfg" / f"{ENV_CONFIG}.yml").is_file():
        raise ValueError(f"Unknown RoboDojo configuration: {ENV_CONFIG}")
    with Client(args.server) as client:
        validate(client.interface)
    url = urlsplit(args.server)
    port = url.port or (443 if url.scheme == "wss" else 80)
    kit = []
    if args.gpu_uuid:
        index = vulkan_device(args.gpu_uuid)
        kit = [f"--kit_args=--/renderer/activeGpu={index} --/renderer/multiGpu/enabled=false"]
    with Results(args.output, args.benchmark) as results:
        for task in shard.select(args.task):
            if not task.isidentifier():
                raise ValueError(f"Invalid RoboDojo task: {task}")
            run_id = f"hwm-{uuid4().hex[:12]}"
            env = dict(os.environ, ROBODOJO_RUN_ID=run_id, EVAL_NUM=str(args.episodes or "native"),
                       HWM_MODEL_SEED="" if args.model_seed is None else str(args.model_seed))
            # Isaac Lab parses --device as an abbreviation of --device_id before registering it.
            if args.device:
                visible = env.get("CUDA_VISIBLE_DEVICES")
                env["CUDA_VISIBLE_DEVICES"] = visible.split(",")[args.device] if visible else str(args.device)
            command = [sys.executable, "-u", "-c", "from examples.benchmarks.robodojo.eval import start_official; start_official()",
                       "--task_name", task, "--env_cfg_type", ENV_CONFIG, "--device_id", "0",
                       "--num_envs", "1", "--policy_name", "hwm_eval", "--port", str(port),
                       "--policy_server_url", args.server, "--additional_info", "hwm",
                       "--seed", str(args.seed), "--headless", "--enable_cameras", *kit]
            run_official(command, args.upstream, env)
            base = args.upstream / "eval_result" / "RoboDojo" / task
            found = list(base.glob(f"hwm_eval/*/*/{run_id}/_result.json"))
            if len(found) != 1:
                raise RuntimeError(f"Expected one official result for RoboDojo {task}/{run_id}, found {len(found)}")
            original = found[0]
            out = args.output / "official" / task / run_id
            out.mkdir(parents=True)
            shutil.copy2(original, out / "_result.json")
            details = json.loads(original.read_text(encoding="utf-8"))["details"]
            if not details or (args.episodes and len(details) != args.episodes):
                raise RuntimeError(f"RoboDojo completed {len(details)}/{args.episodes} requested episodes")
            for value in details.values():
                results.append(dict(task=task, seed=args.seed, **value))


def run_episode(env, client, model_seed=None):
    validate(client.interface)
    cfg = client.interface.config
    if env.obs_manager.collect_freq != cfg["control_hz"]:
        raise ValueError("RoboDojo ARX X5 must collect at 25 Hz")
    history = History(client.interface)
    guard = IKGuard()
    commands = iter(())
    with guarded_solver(env, guard):
        while not env.is_episode_end():
            tick = env.take_action_cnt[0]
            obs = env.get_obs()
            head = rgb(obs, CAMERAS[0])
            history.add(head)
            command = next(commands, None)
            if command is None:
                views = [head, *(rgb(obs, pair) for pair in CAMERAS[1:])]
                task = obs.get("instruction") or obs["instructions"]
                if isinstance(task, (tuple, list)):
                    task = task[0]
                state = encode_observation(obs, ENV_FROM_HEAD_CAMERA)[0]
                request = history.request(views, task, state, tick, model_seed)
                targets, = client.predict([request])
                commands = iter(control_chunk(targets, ENV_FROM_HEAD_CAMERA, cfg))
                command = next(commands)
            env.take_action(guard.correct_command(tick, command))


class DojoClient(Client):
    def call(self, func_name, obs=None):
        if func_name != "reset":
            raise NotImplementedError(func_name)


def eval_one_episode(TASK_ENV, model_client):
    seed = os.environ.get("HWM_MODEL_SEED")
    run_episode(TASK_ENV, model_client, int(seed) if seed else None)


def start_official():
    from client_server.ws import model_client

    model_client.WsModelClient = lambda url, **_: DojoClient(url)
    name = "XPolicyLab.policy.hwm_eval"
    package = sys.modules[name] = ModuleType(name)
    package.__path__ = []
    module = sys.modules[f"{name}.deploy"] = ModuleType(f"{name}.deploy")
    module.eval_one_episode = eval_one_episode
    from src.eval_client import main

    main._restart_or_exit = main._exit_for_shell_restart
    main.main()


def run_official(command, upstream, env):
    for attempt in range(10):
        result = subprocess.run(command, cwd=upstream, env=env)
        if result.returncode not in (99, -6, -11) or attempt == 9:
            result.check_returncode()
            return
        print(f"RoboDojo retry {attempt + 1}: process exited with {result.returncode}", flush=True)
        time.sleep(5)
