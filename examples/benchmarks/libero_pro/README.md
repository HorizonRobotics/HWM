# LIBERO-Pro

Use the same mid-training weights as [LIBERO](../libero/README.md) and
[LIBERO-Plus](../libero_plus/README.md). Local evaluation loads `HorizonRobotics/HWM-0` by default.
Pass `--model DIR` with `--gpus` for a local [model directory](../../../docs/inference.md).
## Setup

After [installing the model environment](../../../docs/installation.md),
run from the repository root. Use a separate client environment because
all three simulators import a package called `libero`.

```bash
sim=assets/sim_assets/libero-pro
git clone https://github.com/Zxy-MLlab/LIBERO-PRO.git "$sim"
git -C "$sim" checkout --detach eafdb809426b13153aa1e4c42d6601844217dfec
client=examples/benchmarks/libero_pro/.venv
python3.11 -m venv "$client"
"$client/bin/python" -m pip install -U pip setuptools wheel
"$client/bin/python" -m pip install -e '.[libero]'

hf download zhouxueyang/LIBERO-Pro --repo-type dataset \
  --revision c86fc3b8293185a6f373677018ff3e37f8391602 \
  --include 'bddl_files/libero_*/*.bddl' 'init_files/libero_*/*.pruned_init' \
  --local-dir "$sim/libero/libero"
```

## Evaluation

```bash
# One episode with a paraphrased instruction
bash examples/benchmarks/libero_pro/eval.sh --gpus 0 \
  --suite libero_spatial_lan --task 0 --episodes 1

# All published single-perturbation suites
bash examples/benchmarks/libero_pro/eval.sh --gpus 0 1
```

The [adapter](eval.py) covers 160 tasks across 16 suites. Choose a base suite
(`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`) and append
`_swap` (position), `_object` (object), `_lan` (language) or `_task` (goal).
The pinned dataset does not provide paired scenes and initial states for
`_env` or combined perturbations.

Each task defaults to 50 initial states. The four base suites allow 220, 280,
300 and 520 control steps respectively, after 10 settling steps. The policy
uses the instruction in the scene, which can differ from the task filename.
Each row in `episodes.jsonl` records both the task ID and the actual instruction.
Use `--model DIR` with `--gpus` to override the default model, or pass
`--server ws://127.0.0.1:46130` instead of `--gpus` to reuse a running server.
