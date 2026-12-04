#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 ]]; then
    echo "Usage: $0 CAMERA_FROM_BASE_JSON EVALUATION_WORKDIR" >&2
    exit 2
fi
geometry=$(realpath "$1")
workdir=$(realpath -m "$2")
cd "$(dirname "$(realpath "$0")")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
revision=b9e7e4ad15f04487908bd484cebc7282c432374a
exec "${POLICY_PYTHON:-python3}" -m hwm.serve --eval-transform "$geometry" \
    --xpolicylab-source "${XPOLICYLAB_SOURCE:?Set XPOLICYLAB_SOURCE}" --source-commit "$revision" \
    --port "${RPC_PORT:-24100}" --e2e-config "$workdir/config/e2e.json"
