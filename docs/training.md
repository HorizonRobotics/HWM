# Fine-tune HWM-0

Install the `posttrain` extra using the [installation guide](installation.md).
Run the commands from the repository root. Training does not require a simulator.

## Start a run

Choose a [benchmark](../examples/benchmarks/README.md) with a training script.
All benchmarks start from `HorizonRobotics/HWM-0`. Use `--pretrained` with
a [local mid-training directory or Hugging Face repo ID](installation.md#model-weights)
to override the default.
Follow the benchmark guide to prepare the dataset under `assets/datasets/NAME/`.
For example, with
[RoboTwin 2.0](../examples/benchmarks/robotwin/README.md):

```bash
bash examples/benchmarks/robotwin/train.sh --stop-after 1
```

This runs one optimizer step without shortening the learning rate schedule.
Omit `--stop-after 1` to train to completion. Use `--dataset-root DIR` and
`--output DIR` to change the data and output directories.

[RoboDojo](../examples/benchmarks/robodojo/README.md#joint-post-training-recommended)
starts joint training directly with the pretrained 20-second history VLM
from the `planner` revision of `HorizonRobotics/HWM-0-RoboDojo`.
Use `--planner-init REPO_ID_OR_DIR` to override the standalone VLM.
Only use `--stage planner` to train a custom planner.

The launchers default to eight GPUs. Set `NPROC_PER_NODE` to change the GPU
count. The global batch must be divisible by the number of GPUs times the
per-GPU micro-batch. Adjust `--micro-batch` and `--global-batch` if needed.

The shared [trainer](../scripts/train.py) reads optimization and sampling
settings from `training` and model overrides from `policy` in the benchmark's
[train.yaml](../examples/benchmarks/robotwin/train.yaml). Pass `--config FILE`
to replace this recipe. The benchmark still supplies its dataset reader
and [processor settings](../examples/benchmarks/robotwin/assets/processor.yaml).

## Resume training

After the one-step run above, continue from `outputs/robotwin/checkpoints/`:

```bash
bash examples/benchmarks/robotwin/train.sh --resume
```

Repeat any path and batch overrides from the original run. Resume requires
the same training and policy settings, dataset path, world size and resolved
paths for the frozen VAE and text encoder. Use a new output directory to start
a different run.

## Use the export

At the end of joint training, the trainer writes EMA weights to
`outputs/robotwin/export/` in the [inference format](inference.md). If export
was interrupted after the final checkpoint, repeat the same command with
`--resume` to export again without another optimizer step.

```bash
bash examples/benchmarks/robotwin/eval.sh --gpus 0 --suite clean --task adjust_bottle --episodes 1 \
  --model outputs/robotwin/export
```

The joint export contains copies of `text_encoder/` and `vae/`. You can move
the entire directory to another machine without the original weights or Hub
cache. Keep `checkpoints/` separately if you plan to resume training.
