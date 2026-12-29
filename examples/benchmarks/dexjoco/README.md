# DexJoCo

The adapter uses the official MuJoCo `rand_obj` task YAML and camera calibration from DexJoCo 8d23b0fa. It applies the official 30-step startup alignment for `click_mouse` and uses native environment termination. HWM replans after 48 native 30 Hz commands. A complete track uses all 11 tasks, 50 rollouts per task and seeds 0, 1 and 2.

## Evaluation

Use a standard export with [robot profiles](../../../docs/inference.md) to switch robots.

From the repository root, create the [client venv](../../../docs/installation.md) and check out the pinned simulator:

```bash
mkdir -p assets/sim_assets
git clone https://github.com/brave-eai/dexjoco.git assets/sim_assets/dexjoco
git -C assets/sim_assets/dexjoco checkout --detach 8d23b0fab23b17a58c4b55f3942e17013aaf8267
client=examples/benchmarks/dexjoco/.venv
sim=assets/sim_assets/dexjoco
python3.11 -m venv "$client"
$client/bin/python -m pip install -U pip setuptools wheel
$client/bin/python -m pip install -e '.[dexjoco]'
$client/bin/python -m pip install -e "$sim/dexjoco"
```

Local evaluation automatically loads [`HorizonRobotics/HWM-0-DexJoCo`](https://huggingface.co/HorizonRobotics/HWM-0-DexJoCo) from the model environment.

```bash
bash examples/benchmarks/dexjoco/eval.sh --gpus 0 --arms right \
  --output results/dexjoco-right
bash examples/benchmarks/dexjoco/eval.sh --gpus 0 --arms both \
  --output results/dexjoco-both
```

The two layouts share one checkpoint. `--arms right` excludes the unobserved hand
from state conditioning and predicted controls. `--arms both` is the default.
Run both configurations for all 11 tasks. Use `--task click_mouse --episodes 1` with the right-arm configuration to check the simulator installation with one rollout per seed.

### Run the policy server separately

Start the server from the HWM model environment. Select `--arms both` to serve the bimanual configuration.

```bash
hwm-serve --model HorizonRobotics/HWM-0-DexJoCo --arms right --port 46130
```

In another shell with the HWM model environment active, connect the evaluator.

```bash
bash examples/benchmarks/dexjoco/eval.sh --server ws://127.0.0.1:46130 \
  --output results/dexjoco-right
```

## Post-training

Prepare the [post-training environment and starting weights](../README.md#fine-tuning).

```bash
hf download DexJoCo/DexJoCo-Datasets-LeRobot \
  --repo-type dataset --revision 5a57c54e55dc5858dd9fb949c5f67c0c9716e6b3 \
  --include 'dexjoco_lerobot_datasets/*' \
  --local-dir assets/datasets/dexjoco
```

Use the
[official DexJoCo LeRobot v3.0 dataset](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-LeRobot/tree/5a57c54e55dc5858dd9fb949c5f67c0c9716e6b3).
The reader uses the `dexjoco_lerobot_datasets/` subset for the calibrated `rand_obj` tasks, with native rotvec actions and synchronized MP4 views.
The [recipe](train.yaml) uses the current HWM-0 bias-free specified encoder
for the Allegro32 channels. Single-arm samples mask the absent left arm and left joints
and fill the missing RGB view with black. Both layouts train on 48 commands at 30 Hz
and up to eight seconds of visual memory.

```bash
bash examples/benchmarks/dexjoco/train.sh
```

The recipe runs for 50,000 optimizer steps. The video and action DiTs warm up to `1e-5` and `1e-4`
over 2,000 steps, then decay to `5e-8` and `5e-7` respectively. The global batch is 256 with 8
samples per GPU per micro-batch. Checkpoints are saved every 5,000 steps.

### Serve the post-trained checkpoint

```bash
hwm-serve --model outputs/dexjoco/export --arms right
```
