# Predict an action chunk

Try a synthetic [LIBERO](../examples/benchmarks/libero/README.md) observation with
the mid-training model, locally or against a running server. Use
`--model /path/to/midtrain` instead of the Hub default for a local export:

```bash
python examples/predict.py
# Or start hwm-serve --model HorizonRobotics/HWM-0 in a separate terminal:
python examples/predict.py --server ws://127.0.0.1:46130
```

Both `HWM0Pipeline.predict` and `Client.predict` return the full action chunk
at the model rate (48 × 20 per observation here). Each benchmark selects or
interpolates actions at its control rate. The LIBERO adapter converts the predicted end-effector
poses into simulator commands.

## Use recorded images

After [installation](installation.md), run [scripts/inference.py](../scripts/inference.py)
from the repository root. This example uses the mid-training model and predicts
from the first observation of an episode, with no prior frames.

```bash
python scripts/inference.py \
  --model HorizonRobotics/HWM-0 \
  --images front.png wrist.png \
  --state state.npy \
  --instruction "Open the top drawer of the cabinet." \
  --output outputs/actions.npy
```

For the default single-arm LIBERO example, use synchronized RGB images
(external view first, wrist view second) and the gripper state at the same
instant. The LIBERO adapter uses the single-arm EEF20 convention:
leave the first 10 values at zero and fill the remaining 10 as follows.

```python
import numpy as np

# T_camera_tool is the 4×4 pose of the gripper tool in the external camera frame.
# opening is the gripper opening fraction: 0 = closed, 1 = fully open.
state = np.zeros(20, dtype=np.float32)
state[10:13] = T_camera_tool[:3, 3]  # position in metres
state[13:19] = T_camera_tool[:3, :2].T.reshape(6)  # first two rotation columns
state[19] = opening
np.save("state.npy", state)
```

The output is a float32 array of shape `(chunk_size, action.size)` at the
model's action rate, before resampling for the simulator.

### Adapt to your robot

The mid-training weights support fixed-base single-arm and dual-arm gripper
tasks. The published `processor/preprocessor_config.json` defaults to LIBERO:
only the second arm slot is active. For a different robot, edit a local copy
of the processor configuration and pass the model directory to `--model`.

- **Arm channels:** Each EEF20 slot stores position, two rotation columns and
  gripper opening as above. For two arms, fill `state[:10]` for the left arm
  and `state[10:]` for the right. Set both `active_state_indices` and
  `active_action_indices` to all indices from 0 through 19. Provide matching
  `interface.state.affine` and `interface.action.affine` normalization for
  both arms. The LIBERO defaults normalize only the second slot.
- **Cameras:** Set `interface.cameras` to match the input views and update
  `sample_defaults.robot_embodiment` and `sample_defaults.camera_description`.
  For a three-camera setup, pass the external, left wrist and right wrist
  images in that order.

If your robot reports a flange pose in the robot base frame, use the camera
extrinsics and flange-to-tool offset to express the tool pose in the camera
frame. See [encode_eef20](../hwm/utils/robotics/geometry.py) and the
[LIBERO adapter](../examples/benchmarks/libero/policy.py) for the input and
output transforms. Other checkpoints specify their camera count and state
format in `interface`; omit `--state` when the state size is zero.

## Model directory

Training exports, local inference and serving use the same layout:

```text
export/
├── config.json                         # model metadata for the Hugging Face Hub
├── model_index.json                    # HWM0Pipeline component paths
├── transformer/
│   ├── config.json                     # video and action architecture, numerical settings
│   └── diffusion_pytorch_model.safetensors  # video, action and optional planner_cross_attn
├── scheduler/scheduler_config.json     # denoising steps, flow shifts, optional seed
├── processor/preprocessor_config.json  # prompts, channel maps, normalization and control clock
├── text_encoder/                       # frozen multimodal encoder and processor
├── vae/                                # frozen video autoencoder
└── planner/                            # only for models with a planner
    ├── planner_config.json             # HWM planner settings
    ├── config.json                     # Qwen configuration, alongside tokenizer assets
    └── model.safetensors               # planner encoder and projections
```

Use `HWM0Pipeline.from_pretrained` for this Diffusers-style layout. The index
is specific to HWM; it is not a registry for `DiffusionPipeline`.
The [model I/O helpers](../hwm/utils/model_io.py) store `video_dit.*`,
`action_dit.*` and optional `planner_cross_attn.*` in the transformer file.
History packing weights live under `video_dit.history_packing.*`. The planner
file uses component-local names (`encoder.*`, `projections.*`).
Older exports with different parameter names must be re-exported before use.

For fine-tuning, resuming a run and copying exports, see [training](training.md).

```python
from hwm import HWM0Pipeline

pipeline = HWM0Pipeline.from_pretrained("HorizonRobotics/HWM-0")
actions = pipeline.predict([observation])
```

See [examples/predict.py](../examples/predict.py)
for an observation with RGB images, an instruction and unnormalized state.

Pass `robot=` for Bench2Dex or `arms=` for DexJoCo to select a profile when
loading. To export a standalone model, including its frozen components:

```python
pipeline = HWM0Pipeline.from_pretrained("HorizonRobotics/HWM-0-DexJoCo", arms="right")
pipeline.save_pretrained("outputs/dexjoco-right")
```

## Simulator evaluation

Start a local server and evaluate on GPU 0 with one command:

```bash
python scripts/evaluate.py --benchmark libero --gpus 0
```

To reuse a [WebSocket server](../deploy/server.py), run
`hwm-serve --model HorizonRobotics/HWM-0` in the model environment. In a second
terminal, run `hwm-eval --benchmark libero --server ws://127.0.0.1:46130`.

Local evaluation defaults to the Hugging Face repo ID in the benchmark's
`eval.yaml`. LIBERO, LIBERO-Plus and LIBERO-Pro use `HorizonRobotics/HWM-0`.
With a remote server, select weights and embodiment options on the server.

Both `--model` and `HWM0Pipeline.from_pretrained` accept a repo ID or a local
directory. See [model weights](installation.md#model-weights) for caching and
offline use. To pin a revision, run
`hf download REPO_ID --revision COMMIT --local-dir /data/models/NAME` and
pass that directory to the loader.

The optional `inference_numerics` setting selects `native` (default) or
`explicit`. The latter preserves the published BF16 gate projection and uses
the reference frozen Qwen kernels. Both use FP32 RMS reduction. Attaching a
planner does not select a numerical mode. A request's `noise_seed` or the CLI
`--seed` overrides `noise_seed`.

## Switching robots

Bench2Dex `--robot` and DexJoCo `--arms` read `robot_profiles` from the exported
processor. Each profile lists half-open channel ranges and, for Bench2Dex,
the robot description used by the text encoder. The default model needs no
override. Geometry and joint statistics stay in the benchmark checkout.

Use a standard export with the desired profiles. For local evaluation, pass
the option with `--gpus`. For remote evaluation, pass it to `hwm-serve`.

```bash
hwm-serve --model HorizonRobotics/HWM-0-DexJoCo --arms right
```
