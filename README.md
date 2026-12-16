<div align="center">
  <h1>HWM-0</h1>
  <p><strong>Scaling Robot Learning through Unified World Modeling</strong></p>
  <p>Horizon Robotics World Model Team</p>
  <p>
    <a href="https://arxiv.org/pdf/2612.24933"><img src="https://img.shields.io/badge/Technical%20Report-PDF-415FD5" alt="Technical Report (PDF)"></a>
    <a href="https://horizonrobotics.github.io/HWM/"><img src="https://img.shields.io/badge/Project_Page-green" alt="Project Page"></a>
    <a href="https://huggingface.co/collections/HorizonRobotics/hwm"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-blue" alt="Hugging Face Models"></a>
    <img src="https://img.shields.io/badge/API-Coming%20Soon-lightgrey" alt="API: Coming Soon">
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
