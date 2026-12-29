# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import sys
import traceback
from argparse import Namespace
from contextlib import ExitStack
from pathlib import Path

from deploy.client import Client

from .policy import PolicyClient
from .omniverse import configure_assets


def evaluate(args, cleanup, status):
    from robolab import constants
    configure_assets(Path(constants.PACKAGE_DIR))

    from robolab.core.environments.factory import get_envs
    from robolab.core.environments.runtime import create_env
    from robolab.core.logging.results import init_experiment
    from robolab.eval import run_episode, summarize_run
    from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs
    from robolab.registrations.droid.camera_presets import WRIST_LEFT_RIGHT

    auto_register_droid_envs(task_dirs=["benchmark"], task=args.task, cameras=WRIST_LEFT_RIGHT)
    scene, = get_envs(task=args.task)
    constants.set_output_dir(args.output)
    filename, results = init_experiment(args.output)
    env, cfg = create_env(scene, device=f"cuda:{args.device}", seed=args.seed, num_envs=1, policy="hwm")
    cleanup.callback(env.close)
    client = cleanup.enter_context(Client(args.server))
    trace = None
    if os.getenv("HWM_ROBOLAB_TRACE") == "1":
        trace = cleanup.enter_context((Path(args.output) / "trajectory.jsonl").open("x"))
    policy = PolicyClient(env, client, f"{args.model_seed}/{args.task}/{args.seed}", trace, status)
    for episode in range(args.episodes):
        outcomes, msgs, timing = run_episode(env, cfg, episode, policy, headless=True,
                                             save_videos=args.video != "none", video_mode=args.video)
        results = summarize_run(
            env_results=outcomes, msgs=msgs, timing=timing, env=env, env_cfg=cfg, num_envs=1,
            run_idx=episode, run_name=f"{scene}_{episode}", task_env=scene, policy="hwm",
            scene_output_dir=args.output, episode_results=results, episode_results_file=filename,
            enable_subtask_progress=True, instruction_type="default",
        )
        env.reset_eval_state()


def main():
    args = Namespace(**json.loads(sys.argv.pop(1)))
    status = Path(args.output) / "status"
    with ExitStack() as cleanup:
        try:
            from isaaclab.app import AppLauncher

            gpu = args.device
            if args.gpu_uuid:
                from scripts.evaluation.devices import vulkan_device

                gpu = vulkan_device(args.gpu_uuid)
            app = AppLauncher(headless=True, enable_cameras=True, multi_gpu=False, device=f"cuda:{args.device}",
                              kit_args=f"--/renderer/activeGpu={gpu} --/renderer/multiGpu/enabled=false").app
            cleanup.callback(app.close)
            evaluate(args, cleanup, status)
            status.write_text("completed")
        except BaseException:
            # Notify the parent before any potentially blocking Isaac cleanup.
            status.write_text("failed\n" + traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
