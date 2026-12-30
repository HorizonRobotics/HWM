<div align="center">
  <h1>HWM-0</h1>
  <p><strong>Scaling Robot Learning through Unified World Modeling</strong></p>
  <p>Horizon Robotics World Model Team</p>
  <p>
    <a href="https://arxiv.org/pdf/2612.24933"><img src="https://img.shields.io/badge/Technical%20Report-PDF-415FD5" alt="Technical Report (PDF)"></a>
    <a href="https://horizonrobotics.github.io/HWM/"><img src="https://img.shields.io/badge/Project_Page-green" alt="Project Page"></a>
    <a href="https://huggingface.co/collections/HorizonRobotics/hwm"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-blue" alt="Hugging Face Models"></a>
    <a href="https://platform.horizon-labs.horizon.auto/docs/hwm-0/"><img src="https://img.shields.io/badge/API-Docs-415FD5" alt="HWM-0 API Docs"></a>
  </p>
</div>

## Introduction

**HWM-0** is a unified world model for scalable robot learning. It learns from human videos, robot demonstrations, and simulated interactions through embodied understanding, world prediction, and action generation.

Consider what a robot can learn from watching someone hang a shirt. Despite differences in embodiment and action representation, similar physical interactions share underlying structures in task semantics, visual dynamics, and task-space motion.

By learning these shared structures within a unified framework, HWM-0 turns diverse physical experience into actionable knowledge for robots.

![A vision-language model encodes the image and instruction. A video transformer predicts future frames, and an action transformer reads video features to predict motion. Two insets show token visibility and the time alignment of video and actions.](assets/hwm-0-architecture.png)

### Key Highlights

- **Unified Learning**: Acquiring broad robot capabilities from diverse physical experience across data sources and embodiments.
- **Scalable Robot Learning**: Improving action prediction, robot execution, and generalization as human experience scales.
- **Unified Instruction Following**: Following task intent across embodied understanding, world prediction, and robot execution.

## Quick start

Start with the **[HWM-0 mid-training checkpoint](https://huggingface.co/HorizonRobotics/HWM-0)**.
You can try pick-and-place, drawer opening and other tabletop tasks on
**fixed-base single-arm or dual-arm robots with grippers** without fine-tuning.
The default setup is a single Franka Panda. For your own robot,
[configure the cameras and arm channels](docs/inference.md#adapt-to-your-robot).

Clone the [HWM repository](https://github.com/HorizonRobotics/HWM):

```bash
git clone https://github.com/HorizonRobotics/HWM.git
cd HWM
```

Follow the [installation guide](docs/installation.md) to set up the model
environment. From the repository root, predict one action chunk from a
synthetic LIBERO observation. No dataset or simulator is needed.

```bash
source .venv/bin/activate
python examples/predict.py
```

The [example](examples/predict.py) downloads HWM-0 and prints
`Actions: (48, 20) float32` followed by the first action. To use local weights,
add `--model /path/to/midtrain`.

[Try recorded images](docs/inference.md#use-recorded-images) · [Python API and serving](docs/inference.md)

## Model Zoo

### Mid-training checkpoint

| Hugging Face model card | Training | Usage |
| --- | --- | --- |
| **[HWM-0](https://huggingface.co/HorizonRobotics/HWM-0)** | Joint video and action training | Powers the **[HWM-0 API](https://platform.horizon-labs.horizon.auto/docs/hwm-0/)** and initializes all post-training recipes |

We evaluate this checkpoint directly on [LIBERO](examples/benchmarks/libero/README.md),
[LIBERO-Plus](examples/benchmarks/libero_plus/README.md) and
[LIBERO-Pro](examples/benchmarks/libero_pro/README.md) without fine-tuning.

### Post-trained policies

| Hugging Face model card | Robot | Benchmark guide |
| --- | --- | --- |
| [HWM-0-RoboTwin](https://huggingface.co/HorizonRobotics/HWM-0-RoboTwin) | AgileX ALOHA | [RoboTwin 2.0](examples/benchmarks/robotwin/README.md) |
| [HWM-0-RoboDojo](https://huggingface.co/HorizonRobotics/HWM-0-RoboDojo) | ARX X5 | [RoboDojo](examples/benchmarks/robodojo/README.md) |
| [HWM-0-Mind2Act](https://huggingface.co/HorizonRobotics/HWM-0-Mind2Act) | ARX X5A | [Mind2Act](examples/benchmarks/mind2act/README.md) |
| [HWM-0-Robocasa365](https://huggingface.co/HorizonRobotics/HWM-0-Robocasa365) | Franka Panda | [RoboCasa365](examples/benchmarks/robocasa365/README.md) |
| [HWM-0-RoboLab](https://huggingface.co/HorizonRobotics/HWM-0-RoboLab) | Franka Panda | [RoboLab](examples/benchmarks/robolab/README.md) |
| [HWM-0-Bench2Dex](https://huggingface.co/HorizonRobotics/HWM-0-Bench2Dex) | 12 robot configurations | [Bench2Dex](examples/benchmarks/bench2dex/README.md) |
| [HWM-0-HandsOn](https://huggingface.co/HorizonRobotics/HWM-0-HandsOn) | ROKAE + Wuji Hand 1 | [HandsOn](examples/benchmarks/handson/README.md) |
| [HWM-0-DexJoCo](https://huggingface.co/HorizonRobotics/HWM-0-DexJoCo) | Franka Panda + Allegro Hand | [DexJoCo](examples/benchmarks/dexjoco/README.md) |

## Benchmarks

The [benchmark guides](examples/benchmarks/README.md) include setup instructions
for 11 evaluation environments and 6 fine-tuning recipes.

### Evaluation

After [setting up LIBERO](examples/benchmarks/libero/README.md), run one
episode with the same mid-training model:

```bash
bash examples/benchmarks/libero/eval.sh --gpus 0 --suite libero_spatial --task 0 --episodes 1
```

Run from the model environment. The [launcher](scripts/evaluate.py) starts
the policy server and runs the simulator in its own environment. Add
`--model /path/to/midtrain` for local weights, or replace `--gpus 0` with
`--server ws://127.0.0.1:46130` to reuse a running server.

### Fine-tuning

Install the [post-training dependencies](docs/installation.md) and prepare the
[RoboTwin 2.0 dataset](examples/benchmarks/robotwin/README.md#post-training).
Training starts from `HorizonRobotics/HWM-0` and uses eight GPUs by default.

```bash
bash examples/benchmarks/robotwin/train.sh --dataset-root /path/to/robotwin
```

Use `--pretrained /path/to/midtrain` for local weights. The [trainer](docs/training.md)
writes a standalone model to `outputs/robotwin/export/`. To evaluate it, pass
`--model outputs/robotwin/export` to the [RoboTwin evaluation](examples/benchmarks/robotwin/README.md#run-evaluation).

[RoboDojo](examples/benchmarks/robodojo/README.md#fine-tuning) uses
[RoboDojo-Subtask](https://huggingface.co/datasets/HorizonRobotics/RoboDojo-Subtask)
and the official RoboDojo videos. Joint training starts
with a [pretrained planner](https://huggingface.co/HorizonRobotics/HWM-0-RoboDojo/tree/planner-v1.0)
that uses 20 seconds of visual history. Training a separate planner is optional.

## Acknowledgments

We thank the teams behind [Qwen](https://github.com/QwenLM),
[RynnBrain](https://github.com/alibaba-damo-academy/RynnBrain),
[StarVLA](https://github.com/starVLA/starVLA),
[Kairos](https://github.com/DAXIAORobotics/kairos),
[Wan2.2](https://github.com/Wan-Video/Wan2.2), and
[FastWAM](https://github.com/yuantianyuan01/FastWAM)
for sharing their research and code with the community.

We also thank the teams who built and maintain the benchmarks we use to
evaluate HWM-0:
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO),
[LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus),
[LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO),
[RoboCasa365](https://github.com/robocasa/robocasa),
[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin),
[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo),
[RoboLab](https://github.com/NVlabs/RoboLab),
[Mind2Act](https://github.com/Mind2Act-Benchmark/Mind2Act_World),
[Bench2Dex](https://github.com/Bench2Dex/Bench2Dex),
[HandsOn](https://github.com/TsinghuaC3I/HandsOn), and
[DexJoCo](https://github.com/brave-eai/dexjoco).

## License

Copyright 2026 Beijing Horizon Information Technology Co., Ltd.

Except for third-party materials, the contents of this repository are licensed
under the [Apache License 2.0](LICENSE). This includes HWM code, documentation,
configuration files and examples. See [NOTICE.md](NOTICE.md) for third-party
copyrights and license terms. For separately distributed model weights,
datasets, simulators and robot assets, see the terms of each release.

## Citation

If you use HWM-0 in your research, please cite the technical report using the [citation file](assets/CITATION.cff) or the BibTeX entry below:

```bibtex
@misc{hwm0_2026,
  title         = {HWM-0 Technical Report: Scaling Robot Learning through Unified World Modeling},
  author        = {{Horizon Robotics World Model Team}},
  year          = {2026},
  eprint        = {2612.24933},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.24933}
}
```
