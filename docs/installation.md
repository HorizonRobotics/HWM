# Install HWM-0

Run all commands from the repository root on Linux x86-64. Use Python 3.11
and an NVIDIA GPU with BF16 support. For CUDA extensions use CUDA Toolkit
12.8 and a compatible compiler (tested with GCC 12). Install Git, Git LFS,
FFmpeg, EGL/OpenGL and any simulator-specific system libraries separately.

## Training, inference and serving

One Python environment serves every HWM-0 model. Use the same environment
for fine-tuning. The optional dependencies are in [pyproject.toml](../pyproject.toml).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel packaging
python -m pip install -e '.[model]' --extra-index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-build-isolation flash-attn==2.8.3 causal-conv1d==1.7.0

# Only for fine-tuning
python -m pip install -e '.[posttrain]' --extra-index-url https://download.pytorch.org/whl/cu128
```

### Model weights

Use a Hugging Face repo ID or a [complete model directory](inference.md) with
`--model` for inference, serving and local evaluation, or `--pretrained` for
[training](training.md). The first load downloads the snapshot to the Hugging Face
cache (normally `~/.cache/huggingface/hub/`). Set `HF_HOME` to move the cache
or `HF_HUB_OFFLINE=1` to use cached snapshots without network access.

To keep weights in a directory of your choice, download them once:

```bash
hf download HorizonRobotics/HWM-0-Bench2Dex --local-dir /data/models/bench2dex
hwm-serve --model /data/models/bench2dex
```

Existing directories take precedence. Use an absolute path or a `./` prefix
to explicitly request a local directory. Only snapshots with the HWM-0
`model_index.json` layout are supported.

## Simulator clients

The wheel includes the model library, deployment client/server and launcher.
The simulator adapters, training recipes and robot assets are source-only.
Use the editable install above for experiments, including the Bench2Dex
`--robot` and DexJoCo `--arms` overrides. Reinstall after changing the package layout.

Use a separate venv for each simulator. The [benchmark guides](../examples/benchmarks/README.md)
give the pinned upstream revisions, Python extras and asset commands. Install
the simulator in its own environment; keep the model environment active in the
shell that launches local servers. For example, after following the LIBERO guide:

```bash
source .venv/bin/activate
hwm-eval --benchmark libero --gpus 0
```

The launcher starts servers with the Python that runs `hwm-eval`. Clients use
`--client-python PATH`, then the benchmark's `.venv/bin/python` under
[examples/benchmarks](../examples/benchmarks/), then the current Python. For
LIBERO-Plus and LIBERO-Pro the directories are `libero_plus` and `libero_pro`. With an existing client venv,
install `python -m pip install -e .` there and specify its Python directly:

```bash
hwm-eval --benchmark libero --server ws://127.0.0.1:46130 \
  --upstream /path/to/LIBERO --client-python /path/to/client/bin/python
```

Paths below are relative to the working directory. Existing checkouts and
datasets can stay in place; overrides apply only to the current command.

| Resource | Default | Override |
| --- | --- | --- |
| Post-training initialization | `HorizonRobotics/HWM-0` | `--pretrained` |
| Evaluation model | Repo ID in `eval.yaml` (LIBERO suites use `HorizonRobotics/HWM-0`) | `--model` with `--gpus` |
| Simulator checkout | `assets/sim_assets/<benchmark>` | `--upstream` |
| Training data | `assets/datasets/<benchmark>` | `--dataset-root` |
