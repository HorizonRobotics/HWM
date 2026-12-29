# Mind2Act

The HWM client uses the official XPolicyLab end-to-end RPC and executes 30 native 30 Hz actions per request. It computes the ARX X5 Link6 pose in the scene's head-camera optical frame. Predicted Joint12 supplies the two arms and the two EEF20 opening channels supply the grippers.

## Evaluation

From the repository root, keep the [model environment](../../../docs/installation.md)
active. Isaac Sim 5.1 pins WebSockets 12, while the official RPC uses 15.
Install Isaac Sim in its own Python 3.11 venv. If you already have a pip installation
of Isaac Sim 5.1, set `isaac` to that venv and skip this block.

```bash
isaac=examples/benchmarks/mind2act/.venv-isaac
python3.11 -m venv "$isaac"
"$isaac/bin/python" -m pip install -U pip
"$isaac/bin/python" -m pip install 'setuptools<81'
"$isaac/bin/python" -m pip install 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com
```

Isaac Sim 5.1 Kit extensions still import `pkg_resources`, so keep setuptools
below 81 in the simulator environment.

Install the evaluator and XPolicyLab in the client venv. Add the simulator's
packages last so the client and its subprocesses use the RPC versions first.

```bash
mkdir -p assets/sim_assets
git clone https://github.com/Mind2Act-Benchmark/Mind2Act_World.git assets/sim_assets/mind2act
git -C assets/sim_assets/mind2act checkout --detach 04f838e8d90ae08c55eab45d7b219b707a7d2895
client=examples/benchmarks/mind2act/.venv
python3.11 -m venv "$client"
$client/bin/python -m pip install -U pip setuptools wheel
git clone https://github.com/XPolicyLab/XPolicyLab.git assets/sim_assets/XPolicyLab
export MIND2ACT_XPOLICYLAB="$PWD/assets/sim_assets/XPolicyLab"
git -C "$MIND2ACT_XPOLICYLAB" checkout --detach 128e626278ef753fa8a86b16e3425a6359388b4c
wheel="$PWD/assets/sim_assets/mind2act_dev-1.0.6-py3-none-any.whl"
curl -fL https://github.com/Mind2Act-Benchmark/Mind2Act_World/releases/download/v1.0.6/mind2act_dev-1.0.6-py3-none-any.whl -o "$wheel"
"$client/bin/python" -m pip install -e '.[mind2act]' "${wheel}[isaac,agent,g05]" \
  "$MIND2ACT_XPOLICYLAB" usd-core==25.5.1 pydantic==2.11.10 typing-extensions==4.12.2
"$isaac/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))' \
  > "$client/lib/python3.11/site-packages/isaacsim.pth"
```

Extract the public DR2 validation assets with `tar` and `zstd`:

```bash
data="$PWD/assets/sim_assets/mind2act-data"
hf download Mind2Act-World/mind2act-dev-assets release-v1.0.1/archives/validation-DR2-01.tar.zst \
  --repo-type dataset --revision 8690686b0b5de5979c3fb516d5888f0df6df4b31 --local-dir "$data"
tar --zstd -xf "$data/release-v1.0.1/archives/validation-DR2-01.tar.zst" -C "$data"
export MIND2ACT_ASSETS="$data/validation/DR2/batch-01/dr2-validation-v1"
spec="$MIND2ACT_ASSETS/validation-scenes/easy/VAL_DR2_easy_001.json"
```

Run `hwm-serve --model HorizonRobotics/HWM-0-Mind2Act` in a separate shell.
The model directory includes the SHA-256 for the official RPC handshake.

```bash
export no_proxy="127.0.0.1,localhost,${no_proxy:-${NO_PROXY:-}}"
bash examples/benchmarks/mind2act/eval.sh --server ws://127.0.0.1:46130 \
  --task "$spec" --device 0 --output results/mind2act
```

Repeat `--task` for each official spec. The scene calibration is read from the assets referenced by the spec. Use the published validation specs for local evaluation. The organizers run the held-out leaderboard evaluation. See the [official submission guide](https://github.com/Mind2Act-Benchmark/Mind2Act_World/blob/main/docs/submission.md).

## Post-training

Prepare the [post-training environment and starting weights](../README.md#fine-tuning).

```bash
hf download Mind2Act-World/mind2act-train \
  --repo-type dataset --revision b3e406ebfd39ef8fca781101f2e5cd80503f9211 \
  --include 'data/*/episode.hdf5' \
  --local-dir assets/datasets/mind2act
```

Use the
[official 30 Hz Mind2Act HDF5 demonstrations](https://huggingface.co/datasets/Mind2Act-World/mind2act-train/tree/b3e406ebfd39ef8fca781101f2e5cd80503f9211).
The reader uses `data/<task>/<difficulty>/<episode>/episode.hdf5` and the commands' native
four-physics-tick alignment. It computes EEF20 labels with the standard station calibration
for all HDF5 trajectories. For DR3 this is an approximation of the scene's training calibration.
The [recipe](train.yaml) uses Link6 poses and joint12 targets, 48 commands at
30 Hz, and up to 20 seconds of visual memory.

```bash
bash examples/benchmarks/mind2act/train.sh
```

The recipe runs for 50,000 optimizer steps. It warms up to `1e-4` over 2,000 steps, then decays to
`5e-7`. The global batch is 256 with 8 samples per GPU per micro-batch. Checkpoints are saved every
5,000 steps.

### Serve the post-trained checkpoint

```bash
hwm-serve --model outputs/mind2act/export
```
