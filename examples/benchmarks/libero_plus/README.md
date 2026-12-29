# LIBERO-Plus

## Evaluation

### Install the environment

Complete the [model setup](../../../docs/installation.md), then run from the repository root:

```bash
mkdir -p assets/sim_assets
git clone https://github.com/sylvestf/LIBERO-plus.git assets/sim_assets/libero-plus
git -C assets/sim_assets/libero-plus checkout --detach 4976dc30028e805ff8094b55501d532c48fec182
client=examples/benchmarks/libero_plus/.venv
python3.11 -m venv "$client"
$client/bin/python -m pip install -U pip setuptools wheel
$client/bin/python -m pip install -e '.[libero-plus]'
```

### Simulation assets

Install ImageMagick on the host. Download and unpack the perturbation assets in the official checkout:

```bash
hf download Sylvest/LIBERO-plus assets.zip --repo-type dataset \
  --revision dd2bd61b7d9a6fef1abc52d606e983b41886a149 --local-dir assets/sim_assets/libero-plus
sim=assets/sim_assets/libero-plus
unzip -oq "$sim/assets.zip" -d "$sim/unpacked"
src=$(find "$sim/unpacked" -type d -path '*/LIBERO-plus-0/assets' -print -quit)
test -d "$src/new_objects" && cp -a "$src" "$sim/libero/libero/"
```

### Model weights

Use the [mid-training model](../../../docs/inference.md) directly.
Local evaluation loads `HorizonRobotics/HWM-0` by default. Override it with `--model REPO_ID_OR_DIR` and `--gpus`.

### Run evaluation

Run from the repository root. `--gpus` selects one server per listed GPU; use `--gpus 0` for one GPU. `--clients-per-server` sets the number of simulation clients on that GPU, and `--batch-size` caps each inference batch.

```bash
source .venv/bin/activate
# eval one episode for a specific task
# bash examples/benchmarks/libero_plus/eval.sh --gpus 0 --suite libero_spatial --task 0 --episodes 1

# eval all suites with default settings
bash examples/benchmarks/libero_plus/eval.sh \
  --gpus 0 1 --clients-per-server 2 --batch-size 2
```

The full run covers all 10,030 variants across four suites: `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`. The default is one episode per variant.
