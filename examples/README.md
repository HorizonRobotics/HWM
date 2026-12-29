# HWM-0 examples

Run the examples from the repository root after [installation](../docs/installation.md).

- [Predict actions](predict.py) from a synthetic LIBERO observation
  or use the [image CLI](../docs/inference.md) with separate RGB files.
- [Benchmark guides](benchmarks/README.md) cover fine-tuning and evaluation.
  Start with [LIBERO](benchmarks/libero/README.md) for evaluation or
  [RoboDojo](benchmarks/robodojo/README.md) for fine-tuning.

Check local prediction with the [mid-training model](benchmarks/libero/README.md)
from Hugging Face or pass `--model /path/to/midtrain` for a local export:

```bash
python examples/predict.py
```
