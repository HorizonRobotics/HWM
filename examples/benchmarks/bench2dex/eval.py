# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0 AND MIT
#
# Path traversal adapted from Bench2Dex (MIT; see assets/LICENSE.bench2dex).
# Copyright (c) 2026 Bench2Dex contributors

"""Run the official Bench2Dex task, budget, randomization and scoring code."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

from deploy.client import Client

from scripts.evaluation.results import Results


PROFILES = ("none", "cov_only", "inv_only", "inv_cov")


def start_official():
    from .geometry import CAMERAS
    from .policy import Bench2DexPolicy

    server, assets, model_seed, vk_index = sys.argv[1:5]
    source = Path.cwd()
    sys.argv = [str(source / "run_policy.py"), *sys.argv[5:]]
    if vk_index:
        import isaaclab.app

        class SingleGpuLauncher(isaaclab.app.AppLauncher):
            def _create_app(self):
                self._sim_app_config.update(active_gpu=int(vk_index), physics_gpu=0, multi_gpu=False)
                super()._create_app()

        isaaclab.app.AppLauncher = SingleGpuLauncher
    spec = importlib.util.spec_from_file_location("bench2dex_run_policy", sys.argv[0])
    official = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = official
    os.environ["DEX2BENCH_DATASET_ROOT"] = assets
    spec.loader.exec_module(official)
    import build.generalization as generalization

    resolve = generalization.resolve_sample_paths

    # Recursion follows Bench2Dex's resolve_sample_paths (MIT; see assets/LICENSE.bench2dex).
    def asset_paths(value, base_dir):
        if isinstance(value, dict):
            return {key: asset_paths(v, base_dir) for key, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(asset_paths(v, base_dir) for v in value)
        if isinstance(value, str):
            for marker in generalization.DATASET_PATH_MARKERS:
                if marker in value:
                    return str(Path(assets) / value.split(marker, 1)[1])
        return resolve(value, base_dir)

    generalization.resolve_sample_paths = asset_paths
    official._DEFAULT_INFERENCE_CAMERAS = CAMERAS
    with Client(server) as client:
        policy = None

        def load_policy(options):
            nonlocal policy
            policy = Bench2DexPolicy(client, options.resolved_robot_key, assets, int(model_seed))
            return policy

        def observation(frames, robot_art, *, instruction, **_):
            limits = official.read_joint_limits(robot_art)
            if limits is None or limits.get("hard") is None:
                raise ValueError("Bench2Dex requires live physical joint limits")
            return policy.observe(frames, robot_art, instruction, limits)

        official._load_policy = load_policy
        official._build_remote_policy_obs = observation
        try:
            official.main()
        finally:
            official.simulation_app.close()


def run_shard(args, shard):
    tasks = {row["task"]: row["robot_key"] for row in json.loads((Path(__file__).parent / "assets/tasks.json").read_text())}
    with Client(args.server) as client:
        robot = client.interface.config["robot"]
    tasks = {task: key for task, key in tasks.items() if key == robot}
    selected, profiles = args.task or list(tasks), args.suite or PROFILES
    if set(selected) - tasks.keys() or set(profiles) - set(PROFILES):
        raise ValueError("Unknown Bench2Dex task or official generalization profile")
    assets = Path(os.environ["BENCH2DEX_ASSETS"]).resolve(strict=True)
    anchors = Path(os.environ["BENCH2DEX_ANCHORS"]).resolve(strict=True) if any(p != "inv_cov" for p in profiles) else None
    if args.gpu_uuid:
        from scripts.evaluation.devices import vulkan_device

        vk_index = str(vulkan_device(args.gpu_uuid))
    else:
        vk_index = ""
    episodes = args.episodes or 50
    with Results(args.output, args.benchmark) as results:
        for task, profile in shard.select((task, profile) for task in selected for profile in profiles):
            command = 'source script/eval_budget.sh && eval_budget_compute "$1" && printf "%s" "$EVAL_EPISODE_STEPS"'
            budget = int(subprocess.check_output(["bash", "-c", command, "_", task], cwd=args.upstream, text=True))
            dest = args.output / "official" / task / profile
            dest.mkdir(parents=True)
            native = [sys.executable, "-u", "-c",
                      "from examples.benchmarks.bench2dex.eval import start_official; start_official()",
                      args.server, str(assets), str(args.model_seed), vk_index, "--policy-type", "REMOTE",
                      "--policy-name", "HWM", "--task", f"scenes/{task}.yaml", "--robot-key", tasks[task],
                      "--no-active-dof", "--enable-rgb", "--headless", "--device", f"cuda:{args.device}",
                      "--num-episodes", str(episodes), "--start-episode", "1", "--episode-steps", str(budget),
                      "--generalization-profile", profile, "--output-dir", str(dest)]
            if profile != "inv_cov":
                native += ["--anchor-dir", str((anchors / task / "replay-generalization").resolve(strict=True))]
            if isaac_assets := os.environ.get("BENCH2DEX_ISAAC_ASSETS"):
                native += [f"--kit_args=--/persistent/isaac/asset_root/cloud={isaac_assets}"]
            subprocess.run(native, cwd=args.upstream, check=True)
            log = dest / "per_episode.jsonl"
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            if (sorted(int(row["episode_index"]) for row in rows) != list(range(1, episodes + 1))
                    or not (dest / "summary.json").is_file()):
                raise RuntimeError(f"Incomplete official Bench2Dex coverage in {dest}")
            for row in rows:
                error = row.get("error")
                if error and not error.startswith(("IK failed at frame", "Degenerate")):
                    raise RuntimeError(f"Bench2Dex infrastructure failure: {error}")
                results.append(dict(task=task, suite=profile, episode=row["episode_index"],
                                    seed=row["episode_seed"], success=bool(row["success"]), error=error))
