# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate a local or remote HWM policy on a benchmark."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

from deploy.cli import add_model_args, batch_size
from hwm.utils.model_io import load_config, resolve_model
from scripts.evaluation.results import merge_results
from scripts.evaluation.worker import stop


ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ROOT / "examples" / "benchmarks"


def launcher_path(value):
    return Path(value).expanduser().resolve()


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def parse():
    benchmarks = {
        path.parent.name.replace("_", "-"): path
        for path in sorted(BENCHMARKS.glob("*/eval.yaml"))
        if (path.parent / "eval.py").is_file()
    }
    if not benchmarks:
        raise SystemExit("Benchmark evaluation requires a source checkout. Run pip install -e . in the repository.")

    # Load only launch settings here. Simulator imports belong in the client venv.
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--benchmark", choices=benchmarks)
    selected, _ = selector.parse_known_args()
    profile = {}
    if selected.benchmark:
        profile = yaml.safe_load(benchmarks[selected.benchmark].read_text())

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--benchmark", required=True, choices=benchmarks, help="Use with --help for benchmark options")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--server", help="Connect to an existing policy server")
    mode.add_argument("--gpus", type=nonnegative, nargs="+", metavar="ID", help="Start a server on each nvidia-smi GPU index")
    parser.add_argument("--clients-per-server", type=int, help="Simulation clients per inference server (default: 1)")
    parser.add_argument("--batch-size", type=batch_size, help="Maximum inference batch per server (default: 2)")
    add_model_args(parser, required=False, model_options=profile.get("model_options", ()))
    parser.add_argument("--server-launcher", type=launcher_path, help="Executable wrapper for the model environment's server command")
    parser.add_argument("--client-launcher", type=launcher_path, help="Executable wrapper for each client process")
    parser.add_argument("--task", action="append", default=[], required=profile.get("require_task", False))
    if profile.get("suite"):
        parser.add_argument("--suite", action="append")
    if not profile.get("fixed_episodes"):
        parser.add_argument("--episodes", type=int)
    for key in ("seed", "episode_start", "settle_steps"):
        if key in profile:
            parser.add_argument("--" + key.replace("_", "-"), type=nonnegative, default=profile[key])
    parser.add_argument("--model-seed", type=nonnegative, default=None if profile.get("use_model_seed") else 42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--client-python", type=Path, help="Python executable for the simulator client")
    parser.add_argument("--upstream", type=Path, help="Official checkout (default: assets/sim_assets/BENCHMARK)")
    parser.add_argument("--device", type=nonnegative)
    args = parser.parse_args()
    if args.gpus is not None:
        if len(set(args.gpus)) != len(args.gpus) or args.device is not None:
            parser.error("--gpus requires unique, nonnegative GPU indices and replaces --device")
        if args.clients_per_server is not None and args.clients_per_server < 1:
            parser.error("--clients-per-server must be positive")
    elif any(x is not None for x in (args.clients_per_server, args.batch_size, args.model, args.robot, args.arms,
                                     args.server_launcher, args.client_launcher)):
        parser.error("--clients-per-server, --batch-size, --model, --robot, --arms and launcher options require --gpus")
    args.device = args.device or 0
    args.profile = profile
    args.env_module = f"examples.benchmarks.{benchmarks[args.benchmark].parent.name}.eval"
    if "episodes" in args and args.episodes is not None and args.episodes < 1:
        parser.error("--episodes must be positive")
    args.task = list(dict.fromkeys(args.task))
    if getattr(args, "suite", None):
        args.suite = list(dict.fromkeys(args.suite))
    if args.gpus:
        args.model = args.model or profile["weights"]
        args.batch_size = args.batch_size or 2
        args.clients_per_server = args.clients_per_server or 1
    else:
        args.server = args.server or "ws://127.0.0.1:46130"
    args.upstream = (args.upstream or Path("assets/sim_assets") / args.benchmark).expanduser().resolve()
    if args.output is not None:
        args.output = args.output.expanduser().resolve()
    return args


def client_runtime(args):
    scene = BENCHMARKS / args.benchmark.replace("-", "_")
    if not args.upstream.is_dir():
        raise SystemExit(f"Missing official checkout: {args.upstream}. Set --upstream DIRECTORY.")
    local = scene / ".venv/bin/python"
    # Resolving the Python symlink would bypass the venv's pyvenv.cfg.
    python = args.client_python or (local if local.is_file() else Path(sys.executable))
    python = python.expanduser().absolute()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise SystemExit(f"Invalid --client-python executable: {python}")
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.pop("VIRTUAL_ENV", None)
    if (python.parent.parent / "pyvenv.cfg").is_file():
        env["VIRTUAL_ENV"] = str(python.parent.parent)
    env["PATH"] = os.pathsep.join([str(python.parent), env.get("PATH", "")])
    paths = [ROOT, *(args.upstream / path for path in args.profile.get("pythonpath", ["."]))]
    env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    cwd = Path.cwd() if args.profile.get("project_cwd") else args.upstream
    return python, cwd, env


def client_command(args, runtime, output, server, rank=0, count=1, gpu=None):
    python, cwd, env = runtime
    settings = dict(vars(args), output=output, server=server, gpu_uuid=gpu, device=0 if gpu else args.device)
    if gpu:
        env = dict(env, CUDA_VISIBLE_DEVICES=gpu)
    command = [str(python), "-u", "-m", "scripts.evaluation.worker",
               json.dumps(settings, default=str), str(rank), str(count)]
    return command, cwd, env


def resolve_gpus(indices):
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
    devices = {int(index): uuid.strip() for index, uuid in (row.split(",") for row in rows.splitlines())}
    if missing := set(indices) - devices.keys():
        raise ValueError(f"Unknown GPU indices: {sorted(missing)}; available: {sorted(devices)}")
    return [devices[index] for index in indices]


def launch(command, cwd, env, log):
    with log.open("x") as stream:
        return subprocess.Popen(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)


def server_command(args):
    command = [sys.executable, "-u", "-m", "deploy.server", "--model", str(args.model),
               "--device", "cuda:0", "--host", "127.0.0.1", "--port", "0", "--batch-size", str(args.batch_size)]
    if args.server_launcher:
        command.insert(0, str(args.server_launcher))
    if args.robot is not None:
        command.extend(["--robot", args.robot])
    if args.arms is not None:
        command.extend(["--arms", args.arms])
    return command


def evaluate_parallel(args, runtime, output, uuids):
    command_base = server_command(args)
    client_wrapper = [str(args.client_launcher)] if args.client_launcher else []
    copies = args.clients_per_server
    count = len(uuids) * copies
    print(f"Results: {output}", flush=True)
    servers, clients, urls, shards = {}, {}, {}, []
    manifest = {"benchmark": args.benchmark, "model": str(args.model), "robot": args.robot, "arms": args.arms,
                "servers": [], "clients": []}
    def interrupt(*_):
        raise KeyboardInterrupt
    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        for i, uuid in zip(args.gpus, uuids, strict=True):
            log = output / f"server-{i}.log"
            ready = output / f"server-{i}.port"
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, HWM_EVAL_OUTPUT=str(output))
            command = [*command_base, "--ready-file", str(ready)]
            servers[i] = launch(command, Path.cwd(), env, log)
            manifest["servers"].append(dict(gpu=i, uuid=uuid, log=log.name))
        deadline = time.monotonic() + 1800
        while True:
            for gpu, proc in servers.items():
                if proc.poll() is not None:
                    raise RuntimeError(f"Server on GPU {gpu} exited ({proc.returncode}): {output}/server-{gpu}.log")
                if gpu not in urls:
                    ready = output / f"server-{gpu}.port"
                    if ready.exists() and (port := ready.read_text().strip()):
                        urls[gpu] = f"ws://127.0.0.1:{int(port)}"
            if len(urls) == len(servers):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for servers on GPUs {sorted(servers.keys() - urls.keys())}")
            time.sleep(.25)
        for server in manifest["servers"]:
            server["url"] = urls[server["gpu"]]
        for rank in range(count):
            index = rank % len(uuids)
            gpu, uuid = args.gpus[index], uuids[index]
            dest = output / f"client-{rank}"
            dest.mkdir()
            command, cwd, env = client_command(args, runtime, dest, urls[gpu], rank, count, uuid)
            clients[rank] = launch([*client_wrapper, *command], cwd, dict(env, HWM_EVAL_OUTPUT=str(output)),
                                   dest / "client.log")
            shards.append(dest)
            manifest["clients"].append(dict(rank=rank, gpu=gpu, server=urls[gpu], output=dest.name))
            print(f"Client {rank}/{count} -> GPU {gpu} -> {urls[gpu]}", flush=True)
        (output / "allocation.json").write_text(json.dumps(manifest, indent=2) + "\n")
        pending = set(clients)
        while pending:
            for gpu, proc in servers.items():
                if proc.poll() is not None:
                    raise RuntimeError(f"Server on GPU {gpu} exited ({proc.returncode}): {output}/server-{gpu}.log")
            for rank in pending.copy():
                status = clients[rank].poll()
                if status is not None:
                    if status:
                        raise RuntimeError(f"Client {rank} exited ({status}): {shards[rank]}/client.log")
                    pending.remove(rank)
            if pending:
                time.sleep(.25)
        summary = merge_results(output, args.benchmark, shards)
        print(f"{summary['successes']}/{summary['episodes']} successes: {output}/summary.json", flush=True)
    except BaseException as exc:
        (output / "summary.json").write_text(json.dumps(dict(benchmark=args.benchmark, complete=False,
                                                             error=str(exc) or type(exc).__name__), indent=2) + "\n")
        raise
    finally:
        try:
            stop([*clients.values(), *servers.values()])
        finally:
            signal.signal(signal.SIGTERM, previous)


def revision(directory):
    try:
        return subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    args = parse()
    runtime = client_runtime(args)
    tag = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = args.output or (Path.cwd() / "runs" / f"{args.benchmark}-{tag}")
    run = dict(args=vars(args), client_python=runtime[0], code_revision=revision(ROOT),
               sdk_revision=revision(args.upstream))
    if args.gpus:
        args.model = resolve_model(args.model)
        run["config"] = load_config(args.model, robot=args.robot, arms=args.arms)
        for launcher in (args.server_launcher, args.client_launcher):
            if launcher and (not launcher.is_file() or not os.access(launcher, os.X_OK)):
                raise SystemExit(f"Invalid launcher executable: {launcher}")
        uuids = resolve_gpus(args.gpus)
    metadata = json.dumps(run, default=str, indent=2)
    output.mkdir(parents=True, exist_ok=False)
    (output / "run.json").write_text(metadata + "\n")
    if args.gpus:
        evaluate_parallel(args, runtime, output, uuids)
    else:
        command, cwd, env = client_command(args, runtime, output, args.server)
        raise SystemExit(subprocess.run(command, cwd=cwd, env=env).returncode)


if __name__ == "__main__":
    main()
