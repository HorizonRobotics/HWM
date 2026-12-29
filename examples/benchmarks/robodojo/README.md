# RoboDojo · ARX X5

Use the [model environment](../../../docs/installation.md) from the repository root.
The simulator is needed only for evaluation. The model and controls follow the
[XPolicyLab HWM0 release](https://github.com/Antu3heng/XPolicyLab/tree/05176a54c2b9118090f78fb466a1f22e18a12fb6/policy/HWM0).

## Evaluation weights

Local evaluation defaults to [`HorizonRobotics/HWM-0-RoboDojo`](https://huggingface.co/HorizonRobotics/HWM-0-RoboDojo).

The [standard model directory](../../../docs/inference.md) includes the planner
encoder and its six linear projections
in `planner/model.safetensors`. The video and action branches and
`planner_cross_attn` live in `transformer/diffusion_pytorch_model.safetensors`.
The separate frozen components are `text_encoder/` and `vae/`.

The release uses explicit inference numerics and a fixed noise seed of 0 at
each replan. Pass `--model-seed` to evaluation to derive a per-tick seed instead.

## Fine-tuning

### Prepare the dataset

Both training stages use [RoboDojo-Subtask](https://huggingface.co/datasets/HorizonRobotics/RoboDojo-Subtask)
for trajectories and frame-level labels, and [RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo)
for the three camera views (63 GB). The official trajectories alone lack `subtask_text`.
Install the [post-training dependencies](../../../docs/installation.md) first.
Run these commands from the repository root. If Hugging Face limits anonymous
downloads on your network, run `hf auth login` and retry the download.

```bash
hf download HorizonRobotics/RoboDojo-Subtask --repo-type dataset \
    --local-dir assets/datasets/robodojo

hf download RoboDojo-Benchmark/RoboDojo --repo-type dataset \
    --revision 7289160159f99f9a65d3dc56921b053e14676326 \
    --include 'data/RoboDojo_lerobot_v21_video/videos/*' \
    --local-dir assets/datasets/robodojo-official

ln -sT ../robodojo-official/data/RoboDojo_lerobot_v21_video/videos \
    assets/datasets/robodojo/videos
```

If you already have the matching LeRobot v2.1 videos, run only the first
download and link your existing directory instead:

```bash
ln -sT /absolute/path/to/RoboDojo_lerobot_v21_video/videos assets/datasets/robodojo/videos
```

The default dataset root is `assets/datasets/robodojo/`. Use `--dataset-root DIR`
for a different location.

### Dataset format

The [dataset reader](dataset.py) takes a single LeRobot v2.1 directory at 25 Hz.
Pass the directory containing `meta/info.json`, `meta/episodes.jsonl`, Parquet files
under `data/` and MP4s under `videos/`. It reads:

- The episode instruction from `tasks[0]` and the frame label from `subtask_text`.
- `timestamp`, `episode_index`, `frame_index`, `observation.state` and `action`.
  Both joint arrays contain left then right [six joints, gripper opening].
  Command row `i` targets observation `i+1`.
- `observation.images.cam_high`, `observation.images.cam_left_wrist` and
  `observation.images.cam_right_wrist` using the paths in LeRobot metadata.

Camera-frame link6 poses and [gripper-event sampling](dataset.py) are computed
from the trajectories. No external annotations, sampling index, URDF or simulator
assets are required. The original simulator HDF5 files alone lack these labels.

### Joint post-training (recommended)

Start directly from the [HWM-0 mid-training model](../../../docs/installation.md#model-weights)
and a pretrained **20-second history planner**. Skip standalone planner training.
The joint run updates the planner together with the video and action models.
The original text encoder and VAE stay frozen.

```bash
bash examples/benchmarks/robodojo/train.sh
```

The default backbone is `HorizonRobotics/HWM-0`. Training and evaluation
use different revisions of `HorizonRobotics/HWM-0-RoboDojo`:

- **Joint training** loads the standalone VLM from the root of the `planner`
  revision, as specified in [train.yaml](train.yaml).
- **Evaluation** loads the complete policy from `main` via [eval.yaml](eval.yaml).

To use local copies of the backbone and standalone planner:

```bash
bash examples/benchmarks/robodojo/train.sh \
  --pretrained /path/to/midtrain --planner-init /path/to/history-vlm
```

`--planner-init` replaces both recipe fields. It accepts a local Transformers
VLM directory or a repo ID whose default revision contains a standalone VLM.
The RoboDojo evaluation model's `planner/` also contains learned projections
and cannot initialize this run. Joint training creates six new projections
and cross-attention layers and exports the policy to `outputs/robodojo/export/`.
Use the same inputs with `--resume` to continue.

In [train.yaml](train.yaml), `training` and `planner_training` are independent
recipes. Both use `shared_dataset` for the subtask lookback and instruction
augmentation.
For each `stack_blocks` or `classify_objects` sample, there is a 50% chance of
replacing the generic instruction with the demonstrated bottom-to-top block
order or category-to-basket mapping. The reader uses the full episode's
`subtask_text` labels only to construct this training instruction. If it cannot
identify three ordered phases, it keeps the original instruction. Set either
probability to 0 to disable rewriting for that task.

The frame-level subtask target stays unchanged. Samples whose label differs
from 30 frames earlier get twice the token loss weight.

The joint [recipe](train.yaml) uses global batch 768. The reference run used
32 GPUs with 24 samples each. Set `NPROC_PER_NODE` and `--micro-batch` for the
available memory; the global batch must divide evenly by their product.
Use `--stop-after 1` for one optimizer step and `--resume` to continue.

The [training recipe](train.yaml) packs the frozen Qwen decoder and the
planner separately. Their per-device token budgets are 7,168 and 15,616 for a
micro-batch of 24. [Sequence packing](../../../hwm/models/vlm/sequence_packing.py)
keeps samples independent and rounds overflow up to the next 256 tokens without
truncation. For smaller micro-batches, reduce `context_length` and
`planner_length` in the recipe as well: unused slots still consume memory.
Omit `sequence_packing` to use padded training. Inference uses ordinary batches.

The frozen encoder receives the current subtask during training. The independent
[planner](../../../hwm/models/vlm/planner.py) predicts it from up to 20
one-second history frames, the current mosaic and the instruction. Six separate
linear projections read layers 4, 8, 12, 16, 20 and 24 at the colon before the
answer. Only the video transformer reads these six tokens. Training adds
`0.005 × subtask CE` to video and EEF20 losses. At inference the planner generates
the text used by the frozen encoder.

### Optional: adapt the understanding VLM to 20 seconds of history

For experiments with your own subtask labels, `--stage planner` starts from
the HWM-0 understanding VLM in `text_encoder/`. It samples up to 20 seconds
of head-camera history at 1 Hz and pools each past frame to a 4 × 4 grid
(16 visual tokens per frame, at most 320). The current multi-camera image
keeps its full visual grid. Only the VLM trains, predicting the annotated
subtask and EOS. The original encoder directory is left intact.

```bash
bash examples/benchmarks/robodojo/train.sh --stage planner
# Use this custom VLM explicitly for a new joint run:
bash examples/benchmarks/robodojo/train.sh \
  --planner-init outputs/robodojo/planner/export
```

The planner reads video, timestamps and subtask labels without loading joint
positions or actions. It uses uniform frame sampling, no color or history jitter, and a 50% chance of requesting full
history. Otherwise the requested length is uniform from 0 to 19 seconds.
The standalone export contains the trained VLM and processor without EMA.
The recipe uses only LeRobot labels. It does not reproduce the original
external annotation fallback or the mixed-data training of the base VLM.

## Evaluation

### Install the environment

Complete the [model setup](../../../docs/installation.md), then run from the repository root. RoboDojo also requires [Isaac Sim 5.1 compatible hardware and drivers](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html).

Install CUDA Toolkit 12.8, a C++ compiler, CMake and Vulkan first.

```bash
mkdir -p assets/sim_assets
git clone https://github.com/RoboDojo-Benchmark/RoboDojo.git assets/sim_assets/robodojo
git -C assets/sim_assets/robodojo checkout --detach a2bf7a7e640eea2d9df9e8d8b967c809d079ad13
git -C assets/sim_assets/robodojo submodule update --init --depth 1 -- XPolicyLab third_party/IsaacLab third_party/curobo
client=examples/benchmarks/robodojo/.venv
sim=assets/sim_assets/robodojo
python3.11 -m venv "$client"
$client/bin/python -m pip install -U pip setuptools wheel
$client/bin/python -m pip install -e '.[robodojo]' \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.nvidia.com
$client/bin/python -m pip install -e "$sim/third_party/IsaacLab/source/isaaclab" \
  -e "$sim/third_party/IsaacLab/source/isaaclab_assets"
$client/bin/python -m pip install --no-build-isolation -e "$sim/third_party/curobo[cu12]"
```

### Simulation assets

```bash
(source examples/benchmarks/robodojo/.venv/bin/activate && cd assets/sim_assets/robodojo && \
  HF_REVISION=7289160159f99f9a65d3dc56921b053e14676326 bash scripts/init_assets.sh)
```

### Run evaluation

The [adapter](policy.py) resamples the full 48-step EEF20 prediction from 30 Hz
to 40 commands at 25 Hz and executes 32 before replanning. It uses the X5 IK
guard and the released gripper compensation. Set the EULA variable only if
you accept the Isaac Sim license.

```bash
export OMNI_KIT_ACCEPT_EULA=YES
# One episode using the published checkpoint
bash examples/benchmarks/robodojo/eval.sh --gpus 0 --task stack_bowls --episodes 1

# All runnable tasks, with the official episode budgets
bash examples/benchmarks/robodojo/eval.sh --gpus 0 1 --clients-per-server 2 --batch-size 2

# Use a fine-tuning export instead
bash examples/benchmarks/robodojo/eval.sh --gpus 0 --task stack_bowls \
  --model outputs/robodojo/export
```

Each GPU runs one server. The launcher writes `episodes.jsonl`, `summary.json`
and the original per-task result files under `official/`.
