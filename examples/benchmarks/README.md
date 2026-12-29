# Benchmarks

| Benchmark guide | Evaluation | Fine-tuning |
| --- | --- | --- |
| [LIBERO](libero/README.md) | [eval.sh](libero/eval.sh) | — |
| [LIBERO-Plus](libero_plus/README.md) | [eval.sh](libero_plus/eval.sh) | — |
| [LIBERO-Pro](libero_pro/README.md) | [eval.sh](libero_pro/eval.sh) | — |
| [RoboCasa365](robocasa365/README.md) | [eval.sh](robocasa365/eval.sh) | — |
| [RoboTwin 2.0](robotwin/README.md) | [eval.sh](robotwin/eval.sh) | [train.sh](robotwin/train.sh) |
| [RoboDojo](robodojo/README.md) | [eval.sh](robodojo/eval.sh) | [train.sh](robodojo/train.sh) |
| [RoboLab](robolab/README.md) | [eval.sh](robolab/eval.sh) | — |
| [Mind2Act](mind2act/README.md) | [eval.sh](mind2act/eval.sh) | [train.sh](mind2act/train.sh) |
| [Bench2Dex](bench2dex/README.md) | [eval.sh](bench2dex/eval.sh) | [train.sh](bench2dex/train.sh) |
| [HandsOn](handson/README.md) | [eval.sh](handson/eval.sh) | [train.sh](handson/train.sh) |
| [DexJoCo](dexjoco/README.md) | [eval.sh](dexjoco/eval.sh) | [train.sh](dexjoco/train.sh) |

Run from the repository root in the [model environment](../../docs/installation.md).
Follow the benchmark guide for weights, data and simulator setup. Training does
not require a running simulator.

## Evaluation

Local evaluation loads the published Hugging Face repo specified by `weights`
in each benchmark's `eval.yaml`. The three LIBERO benchmarks share the
mid-training model, `HorizonRobotics/HWM-0`.
Each `eval.sh` selects the benchmark and forwards all other arguments to
[hwm-eval](../../scripts/evaluate.py). For example, after setting up LIBERO:

```bash
# Start a local server and run one episode.
bash examples/benchmarks/libero/eval.sh --gpus 0 --suite libero_spatial --task 0 --episodes 1

# Or connect to an existing server.
bash examples/benchmarks/libero/eval.sh --server ws://127.0.0.1:46130
```

Run `bash examples/benchmarks/libero/eval.sh --help` to see the options supported
by LIBERO. Options vary by benchmark: for example, HandsOn uses the official
trial budget and does not accept `--episodes` or `--seed`.

Use `--model REPO_ID_OR_DIR` with `--gpus` to override the default. Use `--output DIR`
to choose where to write `run.json`, `episodes.jsonl` and `summary.json`.
Each simulator can use its own [client environment](../../docs/installation.md).

## Fine-tuning

All training recipes initialize from `HorizonRobotics/HWM-0` by default.
Follow the [training guide](../../docs/training.md) to prepare weights and data,
resume a run and evaluate the exported model. Each benchmark guide lists its
dataset requirements.

```bash
bash examples/benchmarks/robotwin/train.sh --dataset-root /path/to/robotwin
```

## What to edit

- `train.yaml`: optimization, sampling and target model settings. Pass `--config FILE`
  for an experiment. The selected benchmark still provides the processor.
- `assets/processor.yaml`: observation and action layout, normalization, prompts
  and channel mappings. The [trainer](../../scripts/train.py) inherits shared
  backbone and schedule settings from the starting model and exports the
  complete target configuration.
- `robots.py` (Bench2Dex and DexJoCo): builds robot profiles from the same joint
  layouts used by the dataset and simulator policy.
- `dataset.py`: training samples. See [Mind2Act](mind2act/dataset.py) for fixed
  strides.
- `eval.yaml`: supported evaluation options, defaults and simulator launch
  settings. The launcher discovers directories containing both `eval.yaml`
  and `eval.py` without importing simulator dependencies.
- `policy.py`: observation and action conversion. `eval.py` runs the simulator.
  LIBERO-Plus and LIBERO-Pro reuse the [LIBERO policy](libero/policy.py).

For Bench2Dex and DexJoCo, see [Switching robots](../../docs/inference.md#switching-robots).

## Licenses

See the [third-party notices](../../NOTICE.md#benchmark-examples-in-the-source-repository)
for code and robot descriptions included here. Separately downloaded simulators,
datasets and assets have their own terms. For example:

- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/README.md#license)
  and [LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO/blob/eafdb809426b13153aa1e4c42d6601844217dfec/README.md#license)
  release their datasets under CC BY 4.0.
  [RoboCasa365](https://github.com/robocasa/robocasa/blob/b4684e6ee37d377cc392e98302a6b916d588b415/README.md#license)
  uses the same license for both assets and datasets.
- [RoboLab](https://github.com/NVlabs/RoboLab/blob/ad45d4f974725d020f82c2b0d77d78533aeba2b3/THIRD_PARTY_NOTICES.md#bundled-assets)
  lists non-commercial terms for some assets.
- [Mind2Act](https://github.com/Mind2Act-Benchmark/Mind2Act_World/blob/04f838e8d90ae08c55eab45d7b219b707a7d2895/THIRD_PARTY.md)
  notes that the upstream X5 profile snapshot grants no additional redistribution rights.
