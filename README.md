# HWM for Mind2Act World

HWM predicts native joint14 controls from three RGB views, a task instruction, and the measured joint positions and gripper openings. The service executes 20 denoising steps in BF16. It returns the first 30 commands from a 48-command prediction. Each rollout keeps up to 20 past head-camera frames at 1 Hz.

## Model files

From the root of this source snapshot, download and verify the [HWM-0-Mind2Act 50k EMA model files](https://huggingface.co/HorizonRobotics/HWM-0-Mind2Act/tree/b4c74a6addefb64f05a38af5bab76abe4a1e1ebf).

```bash
hf download HorizonRobotics/HWM-0-Mind2Act \
  --revision b4c74a6addefb64f05a38af5bab76abe4a1e1ebf --local-dir model
(cd model && sha256sum --check SHA256SUMS)
```

## Runtime

The tested policy environment used Python 3.10, PyTorch 2.8.0 with CUDA 12.8, TorchVision 0.23.0, Transformers 5.14.1, Diffusers 0.35.2, FlashAttention 2.8.1, flash-linear-attention 0.5.1, Accelerate 1.5.2, PyTorch3D 0.7.8, OmegaConf 2.3.1, NumPy 1.26.4, SciPy 1.15.3, Pillow 11.3.0, OpenCV 4.11.0.86, and einops 0.8.1. The RPC integration was tested with Mind2Act evaluator 1.0.2, websockets 15.0.1, msgpack 1.1.0, and XPolicyLab commit `128e626278ef753fa8a86b16e3425a6359388b4c`. Make the evaluator's Python RPC adapters importable from the policy environment. Use the official Isaac Sim environment for the simulator and a Python environment with OpenUSD, NumPy and SciPy for calibration.

## Run a case

Use absolute paths. Set `SPEC` and `ASSET_ROOT` for the official case, `MIND2ACT_SOURCE` for the benchmark checkout and `XPOLICYLAB_SOURCE` for the pinned XPolicyLab checkout. Use a fresh `EVAL_WORKDIR` for each rollout. Select the policy GPU using `CUDA_VISIBLE_DEVICES` in the launcher terminal.

```bash
mkdir -p "$EVAL_WORKDIR"
"$USD_PYTHON" scene_geometry.py --upstream "$MIND2ACT_SOURCE" \
  --spec "$SPEC" --asset-root "$ASSET_ROOT" --output "$EVAL_WORKDIR/camera-from-base.json"
XPOLICYLAB_SOURCE="$XPOLICYLAB_SOURCE" POLICY_PYTHON="$POLICY_PYTHON" \
  bash serve_policy.sh "$EVAL_WORKDIR/camera-from-base.json" "$EVAL_WORKDIR"
```

Once the launcher writes `config/e2e.json`, run the evaluator on the same host in a second terminal. Select a separate simulation GPU. For concurrent rollouts launch one service per rollout and set a unique `RPC_PORT` for each.

```bash
cd "$EVAL_WORKDIR"
"$ISAAC_PYTHON" -m mind2act_eval.cli run --e2e \
  --spec "$SPEC" --asset-root "$ASSET_ROOT" --gpu "$SIM_GPU"
```

The generated identity records HWM, the model source revision and file hashes for the checkpoint, normalization, inference configuration and scene calibration. Diffusion uses the default model random stream independently of the simulator seed.
