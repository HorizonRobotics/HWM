# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""HWM public inference API. Simulator clients do not import the model stack."""

__all__ = ["HWM0Pipeline"]


def __getattr__(name):
    if name == "HWM0Pipeline":
        from .pipeline_hwm0 import HWM0Pipeline

        return HWM0Pipeline
    raise AttributeError(name)
