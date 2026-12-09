import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, nullcontext
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
from urllib.request import Request, urlopen

from .runtime import bind_client, local_servers
from ..config import load_config


def episode(job, *, server, config, model_seed):
    import numpy as np
    from ..shared.rgb import head_view
    from ..shared.wire import pack, unpack
    import gymnasium as gym
    import robocasa.wrappers.gym_wrapper
    from robocasa.utils.dataset_registry_utils import get_task_horizon
    from .adapter import (CausalH264ObservationWrapper, PandaToolFrames, VIDEO_KEY_ORDER, camera_to_world,
                          encode_state, install_writable_mjcf_patch, observation_poses)

    install_writable_mjcf_patch()
    task, seed = job
    limit = int(get_task_horizon(task))
    if limit < 1:
        raise ValueError(f"Invalid official horizon for {task}")
    ee = config["eef20"]
    mean = np.array([*ee["xyz_stats"]["mean"][3:], ee["gripper_stats"]["mean"][1]], np.float32)
    std = np.array([*ee["xyz_stats"]["std"][3:], ee["gripper_stats"]["std"][1]], np.float32)
    stats = config["osc11_statistics"]
    def affine(group):
        return (np.asarray(stats[group]["mean"], np.float32), np.asarray(stats[group]["std"], np.float32) + 1e-8)
    bm, bs = affine("world_base")
    cm, cs = affine("command")
    if stats["command"]["normalization"] != "zscore" or stats["world_base"]["clip"]:
        raise ValueError("Expected unclipped base inputs and z-score action normalization")
    env = CausalH264ObservationWrapper(gym.make("robocasa/" + task, enable_render=True, split="pretrain"))
    try:
        obs, info = env.reset(seed=seed)
        sim = env.unwrapped.env
        if sim.control_freq != 20:
            raise ValueError("Expected native 20 Hz control")
        tool = PandaToolFrames.from_sim(sim.sim, sim.robots[0]).observed_to_tool
        if not np.allclose(tool, config["observed_to_tool"], rtol=0, atol=1e-5):
            raise ValueError("Simulator robot geometry does not match the hwm0 configuration")
        instruction = obs["annotation.human.task_description"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Expected the native task instruction")
        tick = plans = 0
        success = bool(np.any(info.get("success", False)))
        done = False
        history = deque([head_view(obs[VIDEO_KEY_ORDER[0]])], maxlen=161)
        while tick < limit and not success and not done:
            base, hand = observation_poses(obs)
            q = obs["state.gripper_qpos"]
            ee_state = encode_state(camera_to_world(sim.sim, "robot0_agentview_left"), base @ hand, tool, (q[0]-q[1])/.08)
            dims = [10, 11, 12, 19]
            ee_state[:, dims] = (ee_state[:, dims] - mean) / std
            yaw = (np.arctan2(base[1, 0], base[0, 0]) + np.pi) % (2*np.pi) - np.pi
            base_state = (np.array([[*base[:2, 3], yaw]], np.float32) - bm) / bs
            offsets = [d for d in range(-160, 0, 20) if tick + d >= 0]
            noise_seed = int.from_bytes(hashlib.blake2b(f"{model_seed}/{task}/{seed}/{tick}".encode(), digest_size=8).digest(), "big")
            ex = dict(image=[obs[k] for k in VIDEO_KEY_ORDER], lang=instruction, state=ee_state, specified_state=base_state,
                      memory_images=[history[d - 1] for d in offsets], memory_frame_offsets=[d*3//2 for d in offsets],
                      memory_control_step=tick*3//2, noise_seed=noise_seed)
            req = Request(server + "/action", data=pack(ex), headers={"Content-Type": "application/msgpack"})
            with urlopen(req, timeout=900) as response:
                chunk = unpack(response.read())
            if chunk.shape != (48, 11) or not np.isfinite(chunk).all():
                raise ValueError("Malformed policy action")
            plans += 1
            for row in chunk[(np.arange(16)*30 + 19)//20] * cs + cm:
                delta = np.clip(row[:6], -1, 1)
                action = {"action.end_effector_position": delta[:3], "action.end_effector_rotation": delta[3:],
                          "action.gripper_close": np.array([1 if row[6] > 0 else -1], np.float32),
                          "action.base_motion": np.r_[np.clip(row[7:10], -1, 1), 0].astype(np.float32),
                          "action.control_mode": np.array([1 if row[10] > 0 else -1], np.float32)}
                obs, _, term, trunc, info = env.step(action)
                tick += 1
                history.append(head_view(obs[VIDEO_KEY_ORDER[0]]))
                success, done = bool(np.any(info.get("success", False))), bool(term or trunc)
                if success or done or tick >= limit:
                    break
        return dict(task=task, seed=seed, success=success, steps=tick, horizon=limit, plans=plans)
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description="Evaluate hwm0 on the RoboCasa365 benchmark.")
    pick = p.add_mutually_exclusive_group()
    pick.add_argument("--task", action="append", help="Repeat to select individual tasks")
    pick.add_argument("--suite", choices=["all", "atomic", "seen", "unseen"], default="all")
    p.add_argument("--episodes", type=int, default=50, help="Episodes per task")
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--model-seed", type=int, default=42)
    p.add_argument("--clients-per-server", type=int, default=4, help="Number of concurrent simulator clients per policy server (e.g. 4)")
    p.add_argument("--server", help="Use an existing policy server instead of launching local servers")
    p.add_argument("--output", type=Path, required=True, help="A new directory for this run")
    a = p.parse_args()
    from ..shared.wire import POLICY_ID
    suites = load_config("tasks.json")
    all_tasks = sum(suites.values(), [])
    tasks = a.task or (all_tasks if a.suite == "all" else suites[a.suite])
    if (min(a.clients_per_server, a.episodes) < 1 or a.seed_start < 0 or
            set(tasks) - set(all_tasks) or len(tasks) != len(set(tasks))):
        p.error("Expected unique leaderboard tasks, positive counts and nonnegative episode seeds")
    jobs = [(t, s) for t in tasks for s in range(a.seed_start, a.seed_start+a.episodes)]
    a.output.mkdir(parents=True, exist_ok=False)
    def save(name, value):
        (a.output / name).write_text(json.dumps(value, indent=2) + "\n")
    scores = {t: [] for t in tasks}
    servers = nullcontext([(None, None, a.server.rstrip("/"))]) if a.server else local_servers(a.output.parent, len(jobs))
    with servers as endpoints, ExitStack() as stack:
        futures, layout = {}, []
        identity = None
        for i, (gpu, egl, server) in enumerate(endpoints):
            with urlopen(server + "/ready", timeout=15) as response:
                peer = json.load(response)
            cfg = peer.pop("config")
            if (peer["policy"] != POLICY_ID or cfg != load_config("policy.json") or
                    (identity is not None and peer != identity)):
                raise ValueError("Incompatible policy server")
            identity = peer
            shard = jobs[i::len(endpoints)]
            clients = min(a.clients_per_server, len(shard))
            layout.append(dict(gpu=gpu, egl_device=egl, clients=clients))
            pool = ProcessPoolExecutor(max_workers=clients, mp_context=mp.get_context("spawn"),
                                       initializer=bind_client, initargs=(gpu, egl))
            stack.callback(pool.shutdown, cancel_futures=True)
            for job in shard:
                future = pool.submit(episode, job, server=server, config=cfg, model_seed=a.model_seed)
                futures[future] = job
        save("run.json", dict(**identity, split="pretrain", tasks=tasks, episodes_per_task=a.episodes,
                              seed_start=a.seed_start, model_seed=a.model_seed, workers=sum(x["clients"] for x in layout),
                              workers_per_server=a.clients_per_server, servers=layout))
        with (a.output/"episodes.jsonl").open("x") as f:
            for future in as_completed(futures):
                row = future.result()
                if (row["task"], row["seed"]) != futures[future]:
                    raise RuntimeError("Episode identity mismatch")
                scores[row["task"]].append(row["success"])
                print(json.dumps(row), file=f, flush=True)
                print(json.dumps(row), flush=True)
    per_task = {t: sum(v)/len(v) for t, v in scores.items()}
    subsets = {g: [per_task[t] for t in ts if t in per_task] for g, ts in suites.items()}
    save("summary.json", dict(episodes=len(jobs), task_success=per_task,
                              group_success={g: sum(v)/len(v) for g, v in subsets.items() if v},
                              mean_task_success=sum(per_task.values())/len(tasks),
                              full_50_task_50_episode_run=set(tasks)==set(all_tasks) and a.episodes==50 and a.seed_start==0))


if __name__ == "__main__":
    main()
