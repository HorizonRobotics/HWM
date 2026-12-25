# hwm0 · RoboCasa365 evaluation

Use the `hwm` Python package to evaluate the `hwm0` policy on the [RoboCasa365 benchmark](https://robocasa.ai/docs/build/html/benchmarking/benchmarking_overview.html).

## Quick start

On Linux x86_64, you need Git, curl, a C compiler, and an NVIDIA GPU with BF16, a CUDA 12.8-compatible driver and EGL.

```bash
git clone --branch hwm-robocasa365 --single-branch https://github.com/HorizonRobotics/HWM.git
cd HWM
./run.sh --task TurnOnElectricKettle --episodes 1
```

On the first run, the launcher creates `.venv/`, installs the runtime, and downloads the official kitchen assets and the [pinned RoboCasa365 model bundle](https://huggingface.co/HorizonRobotics/HWM-0-Robocasa365/tree/f2cb60e91d777e7f11a0cccaebb388528420a791) (16.14 GiB) into `assets/weights/`. It uses Python 3.12 or 3.11 from `PATH`, or installs a checksummed Python 3.11 inside `.venv/`. Later runs verify the weights locally and download only missing or damaged files.

A prepared Conda or virtual environment is reused. To install into a fresh one, activate it and run `./install.sh`. Set `PYTHON` for a different 3.11/3.12 interpreter with `venv` and Python headers, or `WHEEL_DIR` for local flash-attention and causal-conv1d wheels. To fetch weights without a GPU, run `python -m hwm.evaluation.weights` in the installed environment.

## Evaluate

Each visible GPU runs one policy server; its clients render on the same GPU. Episodes are divided across GPUs by (task, seed) and written to one result set. An external `--server` needs no local weights.

To use an already downloaded model, set `CHECKPOINT` to the directory containing
`transformer/`, `text_encoder/`, and `vae/`. The evaluator loads these components
directly and uses this branch's evaluation configuration. The bundle's top-level
`config.json` is release metadata.

```bash
CHECKPOINT=/path/to/models/robocasa365 ./run.sh --task TurnOnElectricKettle --episodes 1
```

```bash
# All 50 tasks, 50 episodes per task, on GPUs 0 and 1
CUDA_VISIBLE_DEVICES=0,1 BATCH_SIZE=2 OUTPUT=runs/full \
  ./run.sh --suite all --episodes 50 --clients-per-server 4
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `CHECKPOINT` | `assets/weights/` | RoboCasa365 model directory. |
| `CUDA_VISIBLE_DEVICES` | All visible GPUs | Comma-separated device IDs (e.g. `0` or `1,3`). Leave unset to use all available GPUs. |
| `BATCH_SIZE` | `2` | Maximum requests per server inference batch, independent of client count. The server waits up to 20 ms to group requests and runs a smaller batch if fewer are ready. |
| `--suite` / `--task` | `--suite all` | Select `all`, `atomic`, `seen`, or `unseen`; alternatively, repeat `--task NAME` to select individual tasks. |
| `--episodes` / `--seed-start` | `50` / `0` | Episode count **per task** and first simulator seed. Seeds increase by one. |
| `--model-seed` | `42` | Policy noise seed, independent of simulator seeds. |
| `OUTPUT` | New directory under `runs/` | Override with a new directory for this run. See `results/episodes.jsonl` and `results/summary.json` inside it. |
| `READY_TIMEOUT` | `1200` | Seconds to wait for all policy servers to become ready. |
| `KERNEL_CACHE` | `hwm-robocasa` under the user cache directory | Kernel cache shared across runs. |

The actual GPU assignments and client counts are recorded in `results/run.json`.
