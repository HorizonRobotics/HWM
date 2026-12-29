# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0 AND MIT
#
# click_mouse initialization adapted from DexJoCo (MIT; see assets/LICENSE.dexjoco).
# Copyright (c) 2026 Dexjoco contributors

"""Native DexJoCo evaluation with optical-frame EEF20 and Allegro joint targets."""
from contextlib import closing
import random

import numpy as np

from deploy.client import Client

from scripts.evaluation.history import History
from scripts.evaluation.results import Results
from .calibration import _RAND_OBJ_CAMERA_FROM_WORLD, _RAND_OBJ_TASK_CAMERAS
from .robots import palms
from .policy import native_action, predict_actions


FORMAT = "dexjoco_eef20_allegro32_v1"
# The startup target and 30-step alignment follow the official DexJoCo
# click_mouse evaluation protocol (revision 8d23b0fa).
MOUSE_ALIGNMENT = np.array([
    -.44294, .0000013729, 1.517, -3.14156462, -.0000691584035, -.00140317984,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, .263, 0, 0, 0,
])


def rollout(env, client, config, task, seed, episode, model_seed, hands):
    slots = (1, 0) if config["robot_type"] == "dual_arm" else (1,)
    names = (_RAND_OBJ_TASK_CAMERAS[task], "wrist_left", "wrist_right") if len(slots) == 2 else (
        _RAND_OBJ_TASK_CAMERAS[task], None, "wrist")
    camera = np.asarray(_RAND_OBJ_CAMERA_FROM_WORLD[names[0]])
    if {name for name in names if name} != set(config["camera_mapping"].values()):
        raise ValueError(f"DexJoCo camera mapping differs from training for {task}")
    obs, _ = env.reset()
    aligned = 0
    if task == "click_mouse":
        for _ in range(30):
            obs, _, terminated, truncated, info = env.step(native_action([MOUSE_ALIGNMENT]))
            aligned += 1
            if terminated or truncated or info.get("succeed"):
                return bool(info.get("succeed", False)), aligned
    history = History(client.interface)
    tick = 0
    while True:
        main = obs[names[0]]
        images = [obs[name] if name else np.zeros_like(main) for name in names]
        history.add(main)
        actions = predict_actions(client, history, obs, images, hands, slots, camera,
                                  config["prompt"], tick, f"{model_seed}/{task}/{seed}/{episode}")
        for i, rows in enumerate(actions):
            if i:
                history.add(obs[names[0]])
            obs, _, terminated, truncated, info = env.step(native_action(rows))
            tick += 1
            if terminated or truncated or info.get("succeed"):
                return bool(info.get("succeed", False)), tick + aligned


def run_shard(args, shard):
    import yaml
    from dexjoco.tasks import CONFIG_MAPPING

    if args.suite and args.suite != ["rand_obj"]:
        raise ValueError("This DexJoCo EEF20 checkpoint contract requires the calibrated official rand_obj cameras")
    if set(args.task) - _RAND_OBJ_TASK_CAMERAS.keys():
        raise ValueError("Unknown DexJoCo task")
    with Client(args.server) as client, Results(args.output, args.benchmark) as results:
        client.interface.require("dexjoco", {FORMAT: 52}, {FORMAT: 52}, 3)
        cfg = client.interface.config
        if (cfg["control_hz"], cfg["action_hz"], cfg["chunk_size"], cfg["execute_steps"]) != (30, 30, 48, 48):
            raise ValueError("Expected the DexJoCo 48-action Kairos checkpoint at 30 Hz")
        available = [task for task in _RAND_OBJ_TASK_CAMERAS
                     if task.startswith("bimanual_") == (cfg["arms"] == "both")]
        tasks = args.task or available
        if set(tasks) - set(available):
            raise ValueError(f"This DexJoCo model is configured for {cfg['arms']} arm layout")
        hands = list(palms())
        for task, seed in shard.select((task, seed) for task in tasks for seed in range(args.seed, args.seed + 3)):
            specification = args.upstream / "configs" / "rand_obj" / f"{task}.yaml"
            config = yaml.safe_load(specification.read_text())
            random.seed(seed)
            np.random.seed(seed)
            options = dict(policy_mode=True, render_mode="rgb_array", randomize=False, seed=seed, randomize_dynamics=False)
            if config.get("password") is not None:
                options["password"] = config["password"]
            with closing(CONFIG_MAPPING[task]().get_environment(**options)) as env:
                for episode in range(args.episodes or 50):
                    success, steps = rollout(env, client, config, task, seed, episode, args.model_seed, hands)
                    results.append(dict(task=task, suite="rand_obj", seed=seed, episode=episode, steps=steps, success=success))
