# HandsOn

HWM serves the official OpenPI observation contract and returns 30 EEF52 controls per request. The adapter only receives three RGB images, measured state and the instruction. It uses a fixed training-derived head-camera calibration and both hands for every task.

## Evaluation

From the repository root, create the [client venv](../../../docs/installation.md) and check out the pinned simulator:

```bash
mkdir -p assets/sim_assets
git clone https://github.com/TsinghuaC3I/HandsOn.git assets/sim_assets/handson
git -C assets/sim_assets/handson checkout --detach 1ba76dd1a4a2f6d1da5dadd276bd398caf9864d7
client=examples/benchmarks/handson/.venv
sim=assets/sim_assets/handson
python3.11 -m venv "$client"
$client/bin/python -m pip install -U pip setuptools wheel
$client/bin/python -m pip install -e '.[handson]' \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.nvidia.com
$client/bin/python -m pip install --no-deps -e "$sim/handson"
```

Install Isaac Lab **v2.3.2** in the client environment following the
[HandsOn installation guide](https://github.com/TsinghuaC3I/HandsOn/blob/1ba76dd1a4a2f6d1da5dadd276bd398caf9864d7/docs/installation.md)
and make sure `ffmpeg` is on `PATH`. The checkout includes the PhysX evaluation assets;
the demonstration dataset is only needed for training.

For headless evaluation, check that the Isaac Lab startup log loads
`isaaclab.python.headless.rendering.kit`. A modified launcher that forces
`isaaclab.python.kit` can fail with a Warp CUDA copy error on the second camera capture.

Local evaluation automatically loads [`HorizonRobotics/HWM-0-HandsOn`](https://huggingface.co/HorizonRobotics/HWM-0-HandsOn) from the model environment.

```bash
bash examples/benchmarks/handson/eval.sh --gpus 0 --output results/handson
```

This invokes the official `handson-eval-v1` multi-task suite with native PhysX rendering, covering Core-50 and Transfer-16. Use repeated `--task` arguments to select a subset. Each selected task keeps its official trial budget.

### Run the policy server separately

Start the server from the HWM model environment.

```bash
hwm-serve --model HorizonRobotics/HWM-0-HandsOn --port 46130
```

In another shell with the HWM model environment active, connect the evaluator.

```bash
bash examples/benchmarks/handson/eval.sh --server ws://127.0.0.1:46130 --device 0 \
  --output results/handson
```

### Submission results

The original suite run is in `official/` under each client output directory. Use the official `handson.evaluation.suite summarize` command on all suite run directories for the leaderboard task-macro metrics and submission evidence. See the [official leaderboard guide](https://github.com/TsinghuaC3I/HandsOn/blob/main/docs/leaderboard.md).

## Post-training

Prepare the [post-training environment and starting weights](../README.md#fine-tuning).

```bash
hf download Cyan666/HandsOn-Datasets \
  --repo-type dataset --revision 92c956afaa95f2264bf8bef4740b3ebef5bec8ca \
  --include 'meta/*' \
  --include source_manifest.jsonl \
  --include provenance/render_metadata.tar \
  --include 'data/*' \
  --include 'videos/*' \
  --local-dir assets/datasets/handson
```

Use the
[official HandsOn PhysX/Wuji1 LeRobot v2.1 dataset](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/tree/92c956afaa95f2264bf8bef4740b3ebef5bec8ca).
The reader uses the train split from `source_manifest.jsonl`, the original Parquet and MP4 files,
and each episode's camera pose from `provenance/render_metadata.tar`.
The [recipe](train.yaml) uses 48 commands at 30 Hz, eight seconds of visual
memory, the recorded optical camera calibration, and EEF20 plus Wuji40 targets.
An inactive hand supervises a hold if its recorded target is constant and matches the
measured state for the full demonstration.

```bash
bash examples/benchmarks/handson/train.sh
```

The recipe runs for 50,000 optimizer steps. It warms up to `1e-4` over 2,000 steps, then decays to
`5e-7`. The global batch is 256 with 8 samples per GPU per micro-batch. Checkpoints are saved every
5,000 steps.

### Serve the post-trained checkpoint

```bash
hwm-serve --model outputs/handson/export
```
