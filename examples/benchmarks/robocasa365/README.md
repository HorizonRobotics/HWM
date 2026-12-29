# RoboCasa365

## Evaluation

### Install the environment

Complete the [model setup](../../../docs/installation.md), then run from the repository root:

```bash
mkdir -p assets/sim_assets
git clone https://github.com/ARISE-Initiative/robosuite.git assets/sim_assets/robosuite
git -C assets/sim_assets/robosuite checkout --detach 5ce6643f3092639d08f7b0f90ed1c6a84f50552c
git clone https://github.com/robocasa/robocasa.git assets/sim_assets/robocasa365
git -C assets/sim_assets/robocasa365 checkout --detach b4684e6ee37d377cc392e98302a6b916d588b415
client=examples/benchmarks/robocasa365/.venv
sim=assets/sim_assets/robocasa365
python3.11 -m venv "$client"
$client/bin/python -m pip install -U pip setuptools wheel
$client/bin/python -m pip install -e '.[robocasa365]'
$client/bin/python -m pip install --no-deps -e assets/sim_assets/robosuite -e "$sim"
```

### Simulation assets

Run the official kitchen asset downloader using the client Python:

```bash
examples/benchmarks/robocasa365/.venv/bin/python -m robocasa.scripts.download_kitchen_assets
```

### Model weights

Local evaluation defaults to [`HorizonRobotics/HWM-0-Robocasa365`](https://huggingface.co/HorizonRobotics/HWM-0-Robocasa365).
To evaluate a local [HWM-0 model](../../../docs/inference.md), pass
`--model /path/to/export` with `--gpus`.

### Run evaluation

Run from the repository root. `--gpus` selects one server per listed GPU; use `--gpus 0` for one GPU. `--clients-per-server` sets the number of simulation clients on that GPU, and `--batch-size` caps each inference batch.

```bash
source .venv/bin/activate
# eval one episode for a specific task
# bash examples/benchmarks/robocasa365/eval.sh --gpus 0 --task TurnOnElectricKettle --episodes 1

# eval all suites with default settings
bash examples/benchmarks/robocasa365/eval.sh --suite all \
  --gpus 0 1 --clients-per-server 2 --batch-size 2
```

The full run covers all 50 tasks. Use `--suite atomic`, `--suite seen` or `--suite unseen` to select one [task group](assets/tasks.json). The default is 50 episodes per task, with consecutive seeds starting at `--seed` (default 0). Results are in `episodes.jsonl` and `summary.json`.
