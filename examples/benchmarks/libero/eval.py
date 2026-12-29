# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

from deploy.client import Client
from scripts.evaluation.results import Results
from .policy import EEF20, PolicyLoop


SUITES = {"libero_spatial": 400, "libero_object": 400, "libero_goal": 400, "libero_10": 700, "libero_90": 400}
COUNTS = {key: 90 if key == "libero_90" else 10 for key in SUITES}


def episode(client, env, task, initial, horizon, episode_id, args):
    env.reset()
    obs = env.set_init_state(initial)
    for _ in range(args.settle_steps):
        obs, _, _, _ = env.step([0.] * 6 + [-1.])
    policy = PolicyLoop(env, client.interface)
    tick = plans = 0
    views = policy.capture(obs, tick)
    done = False
    while tick < horizon and not done:
        example = policy.request(obs, views, task.language, f"{args.model_seed}/{task.name}/{episode_id}")
        chunk, = client.predict([example])
        plans += 1
        for target in policy.decode(chunk):
            action = policy.control(target)
            obs, _, done, _ = env.step(action.tolist())
            tick += 1
            views = policy.capture(obs, tick)
            if done or tick >= horizon:
                break
    return dict(task=task.name, episode=episode_id, seed=args.seed, success=bool(done),
                steps=tick, horizon=horizon, plans=plans)


def configure_libero(args):
    root = args.upstream / "libero" / "libero"
    if not (root / "benchmark" / "__init__.py").is_file():
        raise SystemExit(f"Not an official LIBERO checkout: {args.upstream}")
    data = {"benchmark_root": root, "bddl_files": root / "bddl_files", "init_states": root / "init_files",
            "datasets": root.parent / "datasets", "assets": root / "assets"}
    config = args.output / "libero_config"
    config.mkdir()
    (config / "config.yaml").write_text(json.dumps({key: str(value) for key, value in data.items()}), encoding="utf-8")
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


def run_shard(args, shard, horizons=SUITES, counts=COUNTS, default_episodes=50, *, use_scene_instruction=False):
    configure_libero(args)
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    if not Path(benchmark.__file__).resolve().is_relative_to(args.upstream):
        raise ValueError(f"LIBERO loaded from {benchmark.__file__}, not from {args.upstream}")
    suites = args.suite or [name for name in horizons if name != "libero_90"]
    if not set(suites) <= horizons.keys():
        raise ValueError(f"Choose one of {', '.join(horizons)}")
    matched = set()
    with Client(args.server) as client, Results(args.output, args.benchmark) as results:
        client.interface.require(args.benchmark, EEF20, EEF20, 2)
        settings = client.interface.config
        resolution = settings.get("render_size", 256)
        bddl = Path(get_libero_path("bddl_files"))
        for suite_name in suites:
            suite = benchmark.get_benchmark(suite_name)()
            if suite.n_tasks != counts[suite_name]:
                raise ValueError(f"Wrong LIBERO source: {suite_name} has {suite.n_tasks} tasks, expected {counts[suite_name]}")
            for task_id in range(suite.n_tasks):
                task = suite.get_task(task_id)
                matches = {task.name, str(task_id)}.intersection(args.task)
                if args.task and not matches:
                    continue
                matched.update(matches)
                n = args.episodes or default_episodes
                indices = shard.indices(args.episode_start, n)
                if not indices:
                    continue
                states = suite.get_task_init_states(task_id)
                if len(states) < args.episode_start + n:
                    raise ValueError(f"{suite_name}/{task_id} only has {len(states)} official initial states")
                for i in indices:
                    env = OffScreenRenderEnv(bddl_file_name=str(bddl / task.problem_folder / task.bddl_file),
                                             camera_heights=resolution, camera_widths=resolution)
                    try:
                        env.seed(args.seed)
                        current = task._replace(language=env.language_instruction) if use_scene_instruction else task
                        result = episode(client, env, current, states[i], horizons[suite_name], i, args)
                        if use_scene_instruction:
                            result["instruction"] = current.language
                    finally:
                        env.close()
                    results.append(dict(result, suite=suite_name, task_id=task_id))
        if missing := set(args.task) - matched:
            raise ValueError(f"Unknown task selectors: {sorted(missing)}")
