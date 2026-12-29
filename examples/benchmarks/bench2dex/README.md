# Bench2Dex

The adapter uses the existing HWM-0 policy with EEF20 and the 314-channel private hand head. The server activates the block for one robot embodiment. The simulator reads live named joints, camera extrinsics and joint limits. Bounds-aware IK converts the predicted wrist poses to arm commands and preserves the learned native hand commands.

## Evaluation

Use a standard export with [robot profiles](../../../docs/inference.md) to switch robots.

From the repository root, create the [client venv](../../../docs/installation.md) and check out the pinned simulator:

```bash
mkdir -p assets/sim_assets
git clone https://github.com/Bench2Dex/Bench2Dex.git assets/sim_assets/bench2dex
git -C assets/sim_assets/bench2dex checkout --detach 1adaa1be0bb462dd3d4425110cdd614b933992c9
client=examples/benchmarks/bench2dex/.venv
python3.11 -m venv "$client"
$client/bin/python -m pip install -U pip setuptools wheel
$client/bin/python -m pip install -e '.[bench2dex]' \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.nvidia.com
```

Complete the Isaac Sim 5.1 and Isaac Lab v2.3.2 installation in the resulting client environment and download the official assets using the [pinned Bench2Dex installation guide](https://github.com/Bench2Dex/Bench2Dex/blob/1adaa1be0bb462dd3d4425110cdd614b933992c9/README.md). Set `BENCH2DEX_ASSETS` to the official dataset asset directory containing `Robots_p/`. Set `BENCH2DEX_ANCHORS` to the directory holding `<task>/replay-generalization/` for each task. Set `BENCH2DEX_ISAAC_ASSETS` if Isaac Sim uses a local mirror of its published runtime assets.

The official scene YAML files also resolve textures and objects relative to
`dex2bench_dataset/` next to the simulator checkout. If your assets are
elsewhere, create this link once from the HWM repository root:

```bash
ln -sT "$(realpath "$BENCH2DEX_ASSETS")" assets/sim_assets/dex2bench_dataset
```

Local evaluation automatically loads [`HorizonRobotics/HWM-0-Bench2Dex`](https://huggingface.co/HorizonRobotics/HWM-0-Bench2Dex) from the model environment.

```bash
bash examples/benchmarks/bench2dex/eval.sh --gpus 0 --task 06_fruit_bowl_loading --episodes 1
```

The default robot is `multi_ur5_rh56dfx_with_flange`. All robots share the same weights.

```bash
bash examples/benchmarks/bench2dex/eval.sh --gpus 0 \
  --robot multi_panda_with_orca \
  --output results/bench2dex-orca
```

### Run the policy server separately

Start the server from the HWM model environment. Pass `--robot NAME` to the server to select another robot.

```bash
hwm-serve --model HorizonRobotics/HWM-0-Bench2Dex --port 46130
```

In another shell with the HWM model environment active, connect the evaluator.

```bash
bash examples/benchmarks/bench2dex/eval.sh --server ws://127.0.0.1:46130 --device 0
```

### Evaluation coverage

The default is 50 episodes per task across the official None, Equi., Inv. and Full channels at the official task budgets. Repeat with all 12 robot keys in the [task manifest](assets/tasks.json) for full 26-task coverage. `--task` restricts to tasks for the active robot. `--suite` accepts `none`, `cov_only`, `inv_only` and `inv_cov`. An explicit `--episodes 1` is useful to check a simulator installation.

Native `per_episode.jsonl` and `summary.json` files are stored under `official/<task>/<profile>/` for submission and score calculation. See the [official leaderboard requirements](https://github.com/Bench2Dex/Bench2Dex-Leaderboard#-result-requirements).

## Post-training

Prepare the [post-training environment and starting weights](../README.md#fine-tuning).

```bash
hf download Bench2Dex/teleopdata \
  --repo-type dataset --revision 513a4600d09216596e7cfd885f6b05a27d204107 \
  --include 'dataset/0[0-79]_*/replay-generalization/*.hdf5' \
  --include 'dataset/08_frypan_stand_pour/replay-generalization/*.hdf5' \
  --include 'dataset/[1-9][0-9]_*/replay-generalization/*.hdf5' \
  --local-dir assets/datasets/bench2dex
```

Use the
[official Bench2Dex HDF5 demonstrations](https://huggingface.co/datasets/Bench2Dex/teleopdata/tree/513a4600d09216596e7cfd885f6b05a27d204107).
Set `BENCH2DEX_ASSETS` to the [official asset directory](https://huggingface.co/datasets/Bench2Dex/Assets/tree/bf65215f844d1fca30750e4cc70d7266650abf0a)
containing `Robots_p/`. The dataset reader uses the URDFs to recover the wrist poses and finger aperture from the recorded state and commands.
It uses the canonical `dataset/<task>/replay-generalization/` episodes and stops the training window before homing.
The [recipe](train.yaml) pairs the anchor observation with the next command
row in its chest-camera frame. It uses 32 commands at 20 Hz and up to eight seconds of
visual memory. Each demonstration activates the shared EEF20 channels and only the
private joint block corresponding to its recorded robot. Each sample uses the
embodiment description from the same robot registry as the evaluation adapter.

```bash
bash examples/benchmarks/bench2dex/train.sh
```

The recipe runs for 80,000 optimizer steps. It warms up to `1e-4` over 2,000 steps, then decays to
`5e-7`. The global batch is 256 with 8 samples per GPU per micro-batch. Checkpoints are saved every
5,000 steps.

### Serve the post-trained checkpoint

```bash
hwm-serve --model outputs/bench2dex/export --robot multi_ur5_rh56dfx_with_flange
```
