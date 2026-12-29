# RoboTwin 2.0

## Evaluation

### Install the environment

Complete the [model setup](../../../docs/installation.md), then run from the repository root.

Install CUDA Toolkit 12.4, a C++ compiler, CMake, Vulkan and unzip first.

```bash
mkdir -p assets/sim_assets
git clone https://github.com/RoboTwin-Platform/RoboTwin.git assets/sim_assets/robotwin
git -C assets/sim_assets/robotwin checkout --detach 11702113eb0ef07d57222e2de88770d020b925c5
git -C assets/sim_assets/robotwin submodule update --init --depth 1 -- XPolicyLab
client=examples/benchmarks/robotwin/.venv
sim=assets/sim_assets/robotwin
python3.11 -m venv "$client"
$client/bin/python -m pip install -U pip setuptools wheel
$client/bin/python -m pip install -e '.[robotwin]' \
  --extra-index-url https://download.pytorch.org/whl/cu124
(source "$client/bin/activate" && cd "$sim" && bash scripts/_install.sh)
```

### Simulation assets

```bash
sim=assets/sim_assets/robotwin
hf download TianxingChen/RoboTwin2.0 background_texture.zip embodiments.zip objects.zip \
  --repo-type dataset --revision 3dc3b798668feb99ac61cc9086d84cbcc3d79186 \
  --local-dir "$sim/assets"
for archive in background_texture embodiments objects; do
  unzip -oq "$sim/assets/$archive.zip" -d "$sim/assets"
done
(source examples/benchmarks/robotwin/.venv/bin/activate && cd "$sim" && python scripts/update_embodiment_config_path.py)
```

### Model weights

Local evaluation defaults to [`HorizonRobotics/HWM-0-RoboTwin`](https://huggingface.co/HorizonRobotics/HWM-0-RoboTwin).
To evaluate a local [HWM-0 model](../../../docs/inference.md), pass
`--model /path/to/export` with `--gpus`.

### Run evaluation

Run from the repository root. Each GPU runs one server. Use `--gpus 0` for a single GPU.

```bash
source .venv/bin/activate

# eval one episode for a specific task
# bash examples/benchmarks/robotwin/eval.sh --gpus 0 --suite clean --task adjust_bottle --episodes 1

# eval all suites with default settings
bash examples/benchmarks/robotwin/eval.sh --suite clean --suite random \
  --gpus 0 1 --clients-per-server 2 --batch-size 2
```

Omit `--task` to run all 50 official tasks. The default is 100 episodes per task in each selected suite (`clean` by default). Results are in `episodes.jsonl` and `summary.json`.

## Post-training

### Install the environment

Run from the repository root:

```bash
source .venv/bin/activate
python -m pip install -e '.[posttrain]' --extra-index-url https://download.pytorch.org/whl/cu128
```

The [ALOHA kinematics](kinematics.py) use the [calibration](assets/kinematics.json)
and [robot description](assets/aloha.urdf) from the [RoboTwin release](https://huggingface.co/HorizonRobotics/HWM-0-RoboTwin/tree/048ff8e5c46e958fca1e6d93554d0869bca75978).
Training needs only the dataset and a pretrained model directory.

### Download data and weights

**Training data:**

```bash
hf download TianxingChen/RoboTwin2.0 lerobot_dataset/RoboTwin_lerobot_v21.zip \
  --repo-type dataset --revision 3dc3b798668feb99ac61cc9086d84cbcc3d79186 \
  --local-dir assets/datasets/robotwin
```

The reader uses the [RoboTwin Clean LeRobot v2.1 archive](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186/lerobot_dataset) directly. Each frame starts a training window with the original episode instruction.

**Starting weights:** Training starts from `HorizonRobotics/HWM-0` by default.
Pass `--pretrained DIR` if the mid-training model is stored elsewhere.

### Run post-training

Run [train.sh](train.sh) from the repository root with `bash examples/benchmarks/robotwin/train.sh`, or invoke the shared script directly:

```bash
torchrun --standalone --nproc-per-node=8 -m scripts.train \
  --benchmark robotwin \
  --output outputs/robotwin
```

The [post-training configuration](train.yaml) trains the video model and both action heads (EEF20 and Joint12) for 10,000 optimizer steps, saving every 500. The global batch is 2,048. With eight GPUs and 16 samples per micro-batch, each optimizer step accumulates 16 micro-batches per GPU.
