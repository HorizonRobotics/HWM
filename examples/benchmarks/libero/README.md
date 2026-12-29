# LIBERO

## Evaluation

### Install the environment

Complete the [model setup](../../../docs/installation.md), then run from the repository root:

```bash
mkdir -p assets/sim_assets
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git assets/sim_assets/libero
git -C assets/sim_assets/libero checkout --detach 8f1084e3132a39270c3a13ebe37270a43ece2a01
client=examples/benchmarks/libero/.venv
python3.11 -m venv "$client"
$client/bin/python -m pip install -U pip setuptools wheel
$client/bin/python -m pip install -e '.[libero]'
```

### Simulation assets

The official checkout contains the simulation assets and initial states.

### Model weights

Use the [mid-training model](../../../docs/inference.md) directly.
Local evaluation loads `HorizonRobotics/HWM-0` by default. Override it with `--model REPO_ID_OR_DIR` and `--gpus`.

### Run evaluation

Run from the repository root. `--gpus` selects one server per listed GPU. `--clients-per-server` sets the number of simulation clients on that GPU, and `--batch-size` caps each inference batch.

```bash
source .venv/bin/activate
# eval one episode for a specific task
# bash examples/benchmarks/libero/eval.sh --gpus 0 --suite libero_spatial --task 0 --episodes 1

# eval all suites with default settings
bash examples/benchmarks/libero/eval.sh \
  --gpus 0 1 --clients-per-server 2 --batch-size 2
```

The full run covers four suites: `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`. The default is 50 initial states per task, starting at index 0.
