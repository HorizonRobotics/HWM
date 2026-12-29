# RoboLab

## Evaluation

### Install the environment

Complete the [model setup](../../../docs/installation.md), then run from the repository root. Simulation requires an RTX GPU with Vulkan support.

```bash
mkdir -p assets/sim_assets
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/NVlabs/RoboLab.git assets/sim_assets/robolab
GIT_LFS_SKIP_SMUDGE=1 git -C assets/sim_assets/robolab checkout --detach ad45d4f974725d020f82c2b0d77d78533aeba2b3
client=examples/benchmarks/robolab/.venv
sim=assets/sim_assets/robolab
python3.11 -m venv "$client"
$client/bin/python -m pip install -U pip setuptools wheel
$client/bin/python -m pip install -e '.[robolab]' \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.nvidia.com
$client/bin/python -m pip install -e "$sim[isaac51]" transformers==4.51.3 huggingface-hub==0.30.2 tyro==0.9.17
```

### Simulation assets

Pull the official assets and cache the NVIDIA scene files referenced by [omniverse.py](omniverse.py). This step requires Git LFS and wget.

```bash
git -C assets/sim_assets/robolab lfs pull
python -m examples.benchmarks.robolab.omniverse | \
  wget --continue --no-host-directories --force-directories \
  --directory-prefix=assets/sim_assets/robolab/.hwm-omniverse --input-file=-
```

### Model weights

Local evaluation defaults to [`HorizonRobotics/HWM-0-RoboLab`](https://huggingface.co/HorizonRobotics/HWM-0-RoboLab).
To evaluate a local [HWM-0 model](../../../docs/inference.md), pass
`--model /path/to/export` with `--gpus`.

### Run evaluation

Run from the repository root. Set `OMNI_KIT_ACCEPT_EULA=Y` only if you accept the [NVIDIA Omniverse license](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html).

```bash
source .venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=Y

# eval one episode for a specific task
# bash examples/benchmarks/robolab/eval.sh --gpus 0 --task BananaInBowlTask --episodes 1

# eval all tasks with default settings
bash examples/benchmarks/robolab/eval.sh --gpus 0 1
```

The full run covers all 120 [tasks](assets/tasks.json) with 10 episodes per task. By default, each GPU runs one server and one simulation client.
