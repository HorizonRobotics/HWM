# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared training sample contract and fixed-stride window construction."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset
from typing_extensions import NotRequired, TypedDict

from hwm.datasets.sampler import shuffled_batches
from hwm.utils.processing import Normalizer, mosaic, resize_with_padding


class TrainingSample(TypedDict):
    """One training window. Only standalone planner samples omit state and action labels."""

    lang: str
    video: np.ndarray          # uint8 [frames, height, width, 3], RGB
    video_pad: np.ndarray      # bool [frames], True for padding
    state: NotRequired[np.ndarray]          # float32 [1, state_dim], normalized
    state_mask: NotRequired[np.ndarray]     # bool, same shape as state; True for valid entries
    action: NotRequired[np.ndarray]         # float32 [horizon, action_dim], normalized
    action_mask: NotRequired[np.ndarray]    # bool, same shape as action; True for valid entries
    memory_images: list[np.ndarray]  # past primary RGB views, oldest first
    memory_times: list[float]        # seconds relative to the observation
    observation: NotRequired[np.ndarray]  # unaugmented mosaic, defaults to video[0]
    robot_embodiment: NotRequired[str]
    subtask: NotRequired[str]            # required with a supervised planner
    subtask_changed: NotRequired[bool]   # differs from the lookback frame


def camera_rows(cameras, frames, past):
    """Read history only from the primary camera, after its video frames."""
    yield cameras[0], np.r_[frames, past]
    for camera in cameras[1:]:
        yield camera, frames


def video_and_history(clips, frame_count):
    primary, *wrists = clips
    frames = zip(primary[:frame_count], *wrists, strict=True)
    video = np.stack([mosaic(views) for views in frames])
    history = [resize_with_padding(image) for image in primary[frame_count:]]
    return video, history


def sequence_labels(values, valid):
    """Split a normalized pose sequence into the observation and future targets."""
    mask = np.broadcast_to(valid[:, None], values[1:].shape)
    return dict(state=values[:1], state_mask=np.ones_like(values[:1], bool),
                action=np.where(mask, values[1:], 0), action_mask=mask)


def time_window(clock, target):
    """Nearest frame indices and padding flags; prefer the earlier frame on ties."""
    right = clock.searchsorted(target).clip(max=len(clock) - 1)
    left = (right - 1).clip(min=0)
    rows = np.where(abs(clock[left] - target) <= abs(clock[right] - target), left, right)
    return rows, (target < clock[0]) | (target > clock[-1])


@dataclass
class Targets:
    cameras: tuple
    instruction: str
    state: np.ndarray
    action: np.ndarray
    state_mask: np.ndarray | bool = True
    action_mask: np.ndarray | bool = True
    embodiment: str | None = None


class BaseDataset(Dataset[TrainingSample]):
    """Map epoch-encoded sample indices to training windows."""

    batch_sampler = shuffled_batches
    length: int

    def __init__(self, path, config):
        self.path = Path(path)
        self.training = config["training"]
        self.cfg = self.training["dataset"]
        self.seed = self.training["seed"]
        self.interface = config["policy"]["interface"]
        self.state_normalizer = Normalizer(self.interface["state"])
        self.action_normalizer = Normalizer(self.interface["action"])

    def __len__(self):
        return self.length

    def init_windows(self, episodes, *, action_offset=0, terminal_frame=0):
        """Set up fixed-stride windows over (source, metadata) episode pairs."""
        self.action_offset = action_offset
        self.terminal_frame = terminal_frame
        self.fps = self.interface["control_hz"]
        video_fps = self.cfg["video_fps"]
        if self.fps != self.interface["action_hz"] or self.fps % video_fps:
            raise ValueError("Expected native-rate actions and an integer RGB stride")
        self.video_offsets = np.arange(self.cfg["video_frames"]) * (self.fps // video_fps)
        history = self.interface["history"]
        self.history_offsets = np.arange(-history["frames"], 0) * history["stride"]
        self.horizon = self.interface["chunk_size"]
        self.state_dim = self.interface["state"]["size"]
        self.action_dim = self.interface["action"]["size"]
        self.episodes = episodes
        self.length = sum(int(row["num_steps"]) for _, row in self.episodes)
        if not self.length:
            raise ValueError(f"No training episodes under {self.path}")

    def __getitem__(self, index: int) -> TrainingSample:
        """Choose an episode uniformly, then a control tick within it."""
        epoch, index = divmod(int(index), len(self))
        rng = np.random.default_rng([self.seed, epoch, index])
        episode = int(rng.integers(len(self.episodes)))
        anchor = int(rng.integers(int(self.episodes[episode][1]["num_steps"])))
        return self.sample(episode, anchor)

    def sample(self, episode, anchor) -> TrainingSample:
        """Assemble a fixed-stride window using the adapter's targets and views."""
        source, record = self.episodes[episode]
        uuid, anchors = record["uuid"], int(record["num_steps"])
        if not 0 <= anchor < anchors:
            raise IndexError(f"Anchor {anchor} is outside episode {uuid}")
        n = anchors + self.terminal_frame
        past = anchor + self.history_offsets
        past = past[past >= 0]
        future = anchor + self.video_offsets
        video_pad = future >= n
        frames = future.clip(max=n - 1)
        rows = anchor + self.action_offset + np.arange(self.horizon)
        target = self.targets(source, record, anchor, rows.clip(max=n - 1), n)
        if not isinstance(target.instruction, str) or not target.instruction.strip():
            raise ValueError(f"Empty instruction in {uuid}")
        state, state_mask = self.state_normalizer.normalize_labels(target.state, 1, target.state_mask)
        valid = (rows < n)[:, None] & target.action_mask
        action, action_mask = self.action_normalizer.normalize_labels(target.action, self.horizon, valid)
        clips = self.views(source, record, camera_rows(target.cameras, frames, past))
        video, history = video_and_history(clips, len(frames))
        sample = TrainingSample(
            lang=target.instruction, video=video, video_pad=video_pad,
            state=state, state_mask=state_mask, action=action, action_mask=action_mask,
            memory_images=history, memory_times=((past - anchor) / self.fps).tolist(),
        )
        if target.embodiment is not None:
            sample["robot_embodiment"] = target.embodiment
        return sample
