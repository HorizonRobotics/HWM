#!/usr/bin/env bash
set -euo pipefail

root=$(dirname "$(realpath "$0")")
prefix=${VIRTUAL_ENV:-${CONDA_PREFIX:-$root/.venv}}
mkdir -p -- "$prefix"
exec 9>"$prefix/.hwm-install.lock"
flock 9
if [[ ${1:-} == --if-needed && -f $prefix/.hwm-ready ]]; then exit 0; fi
if [[ ! -x $prefix/bin/python ]]; then
    py=${PYTHON:-}
    if [[ -z $py ]]; then
        for candidate in python3.12 python3.11; do
            if "$candidate" -c 'import ensurepip, sysconfig, venv
from pathlib import Path
raise SystemExit(not (Path(sysconfig.get_path("include")) / "Python.h").is_file())' 2>/dev/null; then
                py=$candidate
                break
            fi
        done
    fi
    if [[ -z $py ]]; then
        [[ $(uname -sm) == "Linux x86_64" ]] || { echo "Expected Linux x86_64" >&2; exit 1; }
        archive=$(mktemp)
        trap 'rm -f -- "$archive"' EXIT
        dist=cpython-3.11.18+20261201-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz
        curl -fsSL --retry 3 -o "$archive" "https://github.com/astral-sh/python-build-standalone/releases/download/20261201/$dist"
        echo "7fd4150a294393de06f419a5b4f4b76ade73ca6f8e976efc3363e7fe5a2044b2  $archive" | sha256sum -c -
        mkdir -p "$prefix/.python"
        tar -xzf "$archive" --strip-components=1 -C "$prefix/.python"
        rm -f -- "$archive"
        trap - EXIT
        py="$prefix/.python/bin/python3.11"
    fi
    "$py" -c 'import sys; sys.exit(0 if sys.version_info[:2] in ((3,11),(3,12)) else "Install Python 3.11 or 3.12, or set PYTHON to its path.")'
    "$py" -m venv "$prefix"
fi
export PATH="$prefix/bin:$PATH"
py="$prefix/bin/python"
pip=("$py" -m pip)
abi=$("$py" -c 'import sys, sysconfig
if sysconfig.get_platform() != "linux-x86_64" or sys.version_info[:2] not in ((3, 11), (3, 12)):
    sys.exit("Expected Linux x86_64 and Python 3.11 or 3.12")
print("cp%d%d" % sys.version_info[:2])')

"${pip[@]}" install -r "$root/requirements.txt"
"$py" -c 'import sys, torch
if torch.__version__.split("+")[0] != "2.8.0" or torch.version.cuda != "12.8" or not torch.compiled_with_cxx11_abi():
    sys.exit("Expected the PyTorch 2.8.0 CUDA 12.8 wheel with CXX11 ABI")'

wheel() {
    local base=${WHEEL_DIR:-https://github.com/Dao-AILab/$1/releases/download/v$2}
    echo "$base/$3-$2+cu12torch2.8cxx11abiTRUE-$abi-$abi-linux_x86_64.whl"
}
"${pip[@]}" install --no-deps "$(wheel flash-attention 2.8.3 flash_attn)" "$(wheel causal-conv1d 1.7.0 causal_conv1d)"

install_repo() (
    path="$prefix/src/${1##*/}"
    if [[ ! -e $path ]]; then
        git init -q "$path"
        git -C "$path" remote add origin "https://github.com/$1.git"
    fi
    cd "$path"
    [[ -e .git ]] || { echo "Not a Git checkout: $path" >&2; exit 1; }
    if ! git rev-parse -q --verify HEAD >/dev/null; then
        git fetch --depth=1 origin "$2"
        git checkout -q --detach FETCH_HEAD
    fi
    [[ $(git rev-parse HEAD) == "$2" ]] || { echo "Unexpected revision in $path" >&2; exit 1; }
    "${pip[@]}" install --no-deps -e .
)
install_repo ARISE-Initiative/robosuite 5ce6643f3092639d08f7b0f90ed1c6a84f50552c
install_repo robocasa/robocasa b4684e6ee37d377cc392e98302a6b916d588b415

if [[ ! -f $prefix/.hwm-ready ]]; then
    log=$(mktemp)
    trap 'rm -f -- "$log"' EXIT
    "$py" -m robocasa.scripts.download_kitchen_assets --type all <<< y | tee "$log"
    if grep -q "Failed to download" "$log"; then
        echo "Kitchen asset download failed; rerun ./install.sh to retry." >&2
        exit 1
    fi
    touch "$prefix/.hwm-ready"
fi
