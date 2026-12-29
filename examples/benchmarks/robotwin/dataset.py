# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import torch
from torchvision.transforms import functional as TF

from hwm.datasets.base import BaseDataset, TrainingSample, camera_rows, sequence_labels, video_and_history
from hwm.datasets.lerobot import LeRobotReader
from hwm.datasets.sampler import epoch_batches

from .kinematics import AlohaKinematics


CAMERAS = ("observation.images.cam_high", "observation.images.cam_left_wrist", "observation.images.cam_right_wrist")
ROOT = "RoboTwin_lerobot_v21"


def color_jitter(video, strength, seed):
    # One set of factors for the whole clip. Leave text and memory inputs untouched.
    rng = torch.Generator().manual_seed(seed)
    factors = 1 - strength + 2 * strength * torch.rand(3, generator=rng).double()
    ops = (TF.adjust_brightness, TF.adjust_contrast, TF.adjust_saturation)
    frames = torch.from_numpy(video).permute(0, 3, 1, 2)
    for i in torch.randperm(4, generator=rng).tolist():
        if i < len(ops):  # Hue is disabled.
            frames = ops[i](frames, float(factors[i]))
    return frames.permute(0, 2, 3, 1).numpy()


class Dataset(BaseDataset):
    batch_sampler = epoch_batches

    def __init__(self, path, config):
        super().__init__(path, config)
        archive = self.path / "lerobot_dataset" / f"{ROOT}.zip"
        self.reader = LeRobotReader(archive, archive_root=ROOT)
        if self.reader.fps != self.interface["control_hz"]:
            raise ValueError(f"Unexpected robotwin frame rate: {self.reader.fps} Hz")
        self.starts = np.cumsum([0] + [row["length"] for row in self.reader.episodes])
        self.length = int(self.starts[-1])
        if self.length != self.reader.info["total_frames"]:
            raise ValueError("Unexpected RoboTwin frame count")
        self.kinematics = AlohaKinematics()

        history = self.interface["history"]
        self.history_offsets = np.arange(-history["frames"], 0) * history["stride"]
        self.video_ticks = np.arange(self.cfg["video_frames"]) * self.reader.fps
        self.action_ticks = np.arange(self.interface["chunk_size"] + 1) * self.reader.fps

    def labels(self, states, row):
        # Divide only after locating the neighboring frames: the final frame is valid.
        hz = self.interface["action_hz"]
        offsets, remainder = divmod(self.action_ticks, hz)
        last = len(states) - 1
        lo = np.minimum(row + offsets, last)
        hi = np.minimum(lo + 1, last)
        w = (remainder / hz).astype(np.float32)[:, None]
        qpos = states[lo] * (1 - w) + states[hi] * w
        values = self.state_normalizer.normalize(self.kinematics(qpos))
        return sequence_labels(values, self.action_ticks[1:] <= (last - row) * hz)

    def sample(self, episode, row, augment=True, epoch=0):
        data = self.reader.read_trajectory(episode, ["observation.state", "task_index"])
        states = data["observation.state"]
        result = self.labels(states, row)
        past = row + self.history_offsets
        past = past[past >= 0]
        video_fps = self.cfg["video_fps"]
        last = len(states) - 1
        indices = np.rint(row + self.video_ticks / video_fps).astype(int).clip(max=last)
        views = self.reader.read_views(episode, camera_rows(CAMERAS, indices, past))
        video, memory = video_and_history(views, len(indices))
        observation = video[0]
        if augment:
            seed = self.seed + epoch * len(self) + int(self.starts[episode]) + row
            video = color_jitter(video, self.cfg["color_jitter"], seed)
        return TrainingSample(
            **result, lang=self.reader.tasks[data["task_index"][row]], observation=observation,
            video=video, video_pad=self.video_ticks > (last - row) * video_fps, memory_images=memory,
            memory_times=((past - row) / self.reader.fps).tolist(),
        )

    def __getitem__(self, index) -> TrainingSample:
        epoch, index = divmod(int(index), len(self))
        episode = int(self.starts.searchsorted(index, side="right") - 1)
        return self.sample(episode, index - int(self.starts[episode]), epoch=epoch)
