# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared observation, action and timing contract for policies and clients."""

import numpy as np

from .processing import Normalizer


class PolicyInterface:
    def __init__(self, config):
        self.config = config
        self._rows = self._validated_rows(config)
        self.state_normalizer = Normalizer(config["state"])
        self.action_normalizer = Normalizer(config["action"])
        history = config.get("history", {})
        self.history_stride = history.get("stride", config["control_hz"])
        self.history_frames = history.get("frames", 0)
        self.history_offsets = range(-self.history_stride * self.history_frames, 0, self.history_stride)

    def model_tick(self, tick):
        """Convert a control tick or signed offset to the model clock."""
        return tick * self.config["action_hz"] // self.config["control_hz"]

    def history_times(self, obs):
        step = int(obs["memory_control_step"])
        offsets = list(obs["memory_frame_offsets"])
        expected = (self.model_tick(t) for t in self.history_offsets)
        if step < 0 or offsets != [t for t in expected if step + t >= 0] or len(obs["memory_images"]) != len(offsets):
            raise ValueError("Incomplete primary-camera history on the model clock")
        return [tick / self.config["action_hz"] for tick in offsets]

    def check_actions(self, actions, batch_size):
        shape = (batch_size, self.config["chunk_size"], self.config["action"]["size"])
        if actions.shape != shape or not np.isfinite(actions).all():
            raise ValueError(f"Expected finite actions with shape {shape}, got {actions.shape}")

    def rows(self):
        return self._rows.copy()

    @staticmethod
    def validate(config):
        """Check a serialized interface without constructing runtime transforms."""
        PolicyInterface._validated_rows(config)
        Normalizer.validate(config["state"])
        Normalizer.validate(config["action"])

    @staticmethod
    def model_channels(interface, model, kind):
        """Map physical channels to the state or action head."""
        action = model["action"]
        extra = action.get("specified_action_dim", 0)
        if kind == "state":
            state_extra = action.get("specified_state_dim", extra)
            if type(state_extra) is not int or state_extra < 0 or (state_extra and not extra):
                raise ValueError("Invalid extra state width for the action head")
            extra = state_extra
        width = action["action_dim"] + extra
        indices = model[f"{kind}_indices"]
        active = model.get(f"active_{kind}_indices", indices)
        if (len(indices) != interface[kind]["size"] or len(set(indices)) != len(indices)
                or any(type(i) is not int or not 0 <= i < width for i in indices)):
            raise ValueError(f"Invalid model {kind} index mapping")
        if any(type(i) is not int for i in active) or len(set(active)) != len(active):
            raise ValueError(f"Invalid active {kind} channels")
        if kind == "state":
            if not set(active) <= set(indices):
                raise ValueError("Active state channels must be observed")
        elif not set(active) <= set(range(width)) or not set(indices).intersection(active):
            raise ValueError("Invalid active action channels")
        return width, indices, active

    @staticmethod
    def _validated_rows(config):
        """Check the physical interface and return the execution indices."""
        if not isinstance(config, dict):
            raise ValueError("Expected an inference interface object")
        names = config["benchmarks"]
        if not isinstance(names, list) or not names or not all(isinstance(x, str) and x for x in names):
            raise ValueError("Expected one or more compatible benchmark names")
        for key in ("cameras", "chunk_size", "action_hz", "control_hz", "execute_steps"):
            if type(config[key]) is not int or config[key] < 1:
                raise ValueError(f"{key} must be a positive integer")
        for kind in ("state", "action"):
            spec = config[kind]
            minimum = 0 if kind == "state" else 1
            if type(spec["size"]) is not int or spec["size"] < minimum or not isinstance(spec["format"], str):
                raise ValueError(f"Invalid {kind} interface")
        history = config.get("history", {})
        for key in ("stride", "frames"):
            if key in history and (type(history[key]) is not int or history[key] < 1):
                raise ValueError(f"history.{key} must be a positive integer")

        ticks = np.arange(config["execute_steps"], dtype=np.int64) * config["action_hz"]
        mode = config.get("resample", "floor")
        if mode == "ceil":
            ticks += config["control_hz"] - 1
        elif mode != "floor":
            raise ValueError(f"Unsupported action resampling: {mode}")
        rows = ticks // config["control_hz"]
        if rows[-1] >= config["chunk_size"]:
            raise ValueError("Execution horizon exceeds the predicted action chunk")
        return rows

    def require(self, benchmark, state_formats, action_formats, cameras):
        cfg = self.config
        if benchmark not in cfg["benchmarks"]:
            raise ValueError(f"This model does not support {benchmark}")
        for kind, formats in (("state", state_formats), ("action", action_formats)):
            spec = cfg[kind]
            if formats.get(spec["format"]) != spec["size"]:
                raise ValueError(f"Unsupported {benchmark} {kind}: {spec['format']} ({spec['size']}D)")
        if cfg["cameras"] != cameras:
            raise ValueError(f"{benchmark} requires {cameras} camera views")
