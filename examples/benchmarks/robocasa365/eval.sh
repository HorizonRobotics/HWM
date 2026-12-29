#!/usr/bin/env bash
# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

exec hwm-eval --benchmark robocasa365 "$@"
