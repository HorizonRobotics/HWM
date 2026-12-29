#!/usr/bin/env bash
# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Run from the repository root in the post-training environment.
exec torchrun --standalone --nproc-per-node="${NPROC_PER_NODE:-8}" -m scripts.train --benchmark bench2dex "$@"
