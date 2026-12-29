# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import numpy as np

from deploy.client import Client

from scripts.evaluation.history import History
from scripts.evaluation.robosuite import PandaToolFrames
from scripts.evaluation.results import Results
from .policy import VIDEO_KEY_ORDER, native_action, predict_actions


def episode(client, task, seed, model_seed):
    import gymnasium as gym
    import robocasa.wrappers.gym_wrapper
    from robocasa.utils.dataset_registry_utils import get_task_horizon

    from .environment import CausalH264ObservationWrapper, install_writable_mjcf_patch

    cfg = client.interface.config
    install_writable_mjcf_patch()
    horizon = int(get_task_horizon(task))
    if horizon < 1:
        raise ValueError(f"Invalid official horizon for {task}")
    env = gym.make(f"robocasa/{task}", enable_render=True, split="pretrain")
    try:
        if cfg.get("rgb_codec") == "causal_h264":
            env = CausalH264ObservationWrapper(env)
        elif cfg.get("rgb_codec", "raw") != "raw":
            raise ValueError("Unsupported RoboCasa365 RGB codec")
        obs, info = env.reset(seed=seed)
        sim = env.unwrapped.env
        if sim.control_freq != cfg["control_hz"]:
            raise ValueError(f"Expected {cfg['control_hz']} Hz control, found {sim.control_freq}")
        tool = PandaToolFrames.from_sim(sim.sim, sim.robots[0]).observed_to_tool
        if "observed_to_tool" in cfg and not np.allclose(tool, cfg["observed_to_tool"], rtol=0, atol=1e-5):
            raise ValueError("Simulator robot geometry does not match the model")
        instruction = obs["annotation.human.task_description"]
        success, done = bool(np.any(info.get("success", False))), False
        tick = plans = 0
        history = History(client.interface)
        history.add(obs[VIDEO_KEY_ORDER[0]])
        while tick < horizon and not success and not done:
            chunk = predict_actions(client, history, obs, sim.sim, tool, instruction, tick,
                                    f"{model_seed}/{task}/{seed}")
            plans += 1
            for row in chunk:
                obs, _, terminated, truncated, info = env.step(native_action(row))
                tick += 1
                history.add(obs[VIDEO_KEY_ORDER[0]])
                success = bool(np.any(info.get("success", False)))
                done = bool(terminated or truncated)
                if success or done or tick >= horizon:
                    break
        return dict(task=task, seed=seed, success=success, steps=tick, horizon=horizon, plans=plans)
    finally:
        env.close()


def run_shard(args, shard):
    groups = json.loads((Path(__file__).parent / "assets" / "tasks.json").read_text(encoding="utf-8"))
    groups["all"] = [task for group in groups.values() for task in group]
    suites = args.suite or ["all"]
    if not set(suites) <= groups.keys():
        raise ValueError(f"Choose one of {', '.join(groups)}")
    available = list(dict.fromkeys(task for suite in suites for task in groups[suite]))
    tasks = args.task or available
    if not set(tasks) <= set(available):
        raise ValueError(f"Unknown RoboCasa365 tasks: {sorted(set(tasks) - set(available))}")
    with Client(args.server) as client, Results(args.output, args.benchmark) as results:
        client.interface.require(args.benchmark, {"robocasa365_eef20_base": 23}, {"robocasa365_osc11": 11}, 3)
        for task in tasks:
            for seed in shard.indices(args.seed, args.episodes or 50):
                results.append(episode(client, task, seed, args.model_seed))
