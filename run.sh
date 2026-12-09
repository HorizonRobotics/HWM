#!/usr/bin/env bash
set -euo pipefail

root=$(dirname "$(realpath "$0")")
prefix=${VIRTUAL_ENV:-${CONDA_PREFIX:-$root/.venv}}
export PYTHONPATH="$root"
case ${1:-} in -h|--help) exec "${PYTHON:-python3}" -m hwm.evaluation.runner --help ;; esac

export CHECKPOINT="${CHECKPOINT:-$root/assets/weights/final_ema.pt}"
export ASSETS="${ASSETS:-$root/assets/weights}"
if [[ ! -f $prefix/.hwm-ready ]] && {
    [[ $prefix == "$root/.venv" ]] || ! "$prefix/bin/python" -c 'from importlib.util import find_spec
from pathlib import Path
import sys
sim = find_spec("robocasa")
assets = Path(sim.origin).parent / "models/assets/objects/lightwheel" if sim else None
ready = sys.version_info[:2] in ((3, 11), (3, 12)) and find_spec("flash_attn") and assets and assets.is_dir()
raise SystemExit(not ready)' 2>/dev/null
}; then
    prefix="$root/.venv"
    env -u VIRTUAL_ENV -u CONDA_PREFIX "$root/install.sh" --if-needed
fi
python=("$prefix/bin/python" -P -u -m)
export PATH="$prefix/bin:$PATH"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl

cache=${KERNEL_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/hwm-robocasa}
export TRITON_CACHE_DIR="$cache/triton" PYTORCH_KERNEL_CACHE_PATH="$cache/torch"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export no_proxy="127.0.0.1,localhost,${no_proxy:-}" NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
mkdir -p -- "$TRITON_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH"
if [[ -n ${OUTPUT:-} ]]; then
    mkdir -p -- "$(dirname "$OUTPUT")"
    mkdir -- "$OUTPUT"
else
    mkdir -p -- "$root/runs"
    OUTPUT=$(mktemp -d "$root/runs/eval-XXXXXXXX")
fi
echo "Simulator log: $OUTPUT/simulator.log"
setsid "${python[@]}" hwm.evaluation.runner "$@" --output "$OUTPUT/results" >"$OUTPUT/simulator.log" 2>&1 &
sim=$!
trap 'kill -TERM -- "-$sim" 2>/dev/null || true; wait "$sim" 2>/dev/null || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
wait "$sim" || { rc=$?; tail -n 25 "$OUTPUT/simulator.log" >&2; exit "$rc"; }
echo "Results: $OUTPUT/results/summary.json"
