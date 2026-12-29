# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0 AND MIT
#
# Critical-phase sampling adapted from VPP2 (MIT; see assets/LICENSE.VPP2).
# Copyright (c) 2026 The FastWAM Authors

"""RoboDojo LeRobot v2.1: joint trajectories, three RGB streams and Preview labels."""

import re
from functools import lru_cache
from itertools import groupby

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torchvision.transforms import functional as TF

from hwm.datasets.base import BaseDataset, TrainingSample, camera_rows, sequence_labels, time_window, video_and_history
from hwm.datasets.lerobot import LeRobotReader


CAMERAS = ("observation.images.cam_high", "observation.images.cam_left_wrist", "observation.images.cam_right_wrist")
TASK_INSTRUCTIONS = {
    "stack_blocks": "Stack the three blocks with different textures.",
    "classify_objects": "Sort the objects by category into the three baskets.",
}


def compose_instruction(task, subtasks):
    """Describe the demonstrated goal without changing the order of its three phases."""
    if any(not isinstance(label, str) or not label.strip() for label in subtasks):
        return None
    phases = [text for text, _ in groupby(" ".join(label.split()) for label in subtasks)]
    if len(phases) != 3:
        return None
    if task == "stack_blocks":
        patterns = (
            r"Place the (.+) block as the base block\.",
            r"Stack the (.+) block as the middle block on top of the base\.",
            r"Stack the (.+) block as the top block to complete the tower\.",
        )
        blocks = []
        for pattern, phase in zip(patterns, phases):
            match = re.fullmatch(pattern, phase)
            if not match:
                return None
            blocks.append(match[1])
        return (f"stack the blocks from bottom to top in the order of {blocks[0]}, "
                f"{blocks[1]}, and {blocks[2]}, then reset the robot arm.")
    if task == "classify_objects":
        categories = []
        for phase, basket in zip(phases, ("left white", "middle blue", "right red")):
            end = ", then return to origin" if basket == "right red" else " until that category is finished"
            match = re.fullmatch(rf"Place (.+ objects|gold-colored rings) into the {basket} basket{end}\.", phase)
            if not match:
                return None
            category = match[1].removesuffix(" objects")
            categories.append("gold-colored ring" if match[1] == "gold-colored rings" else category)
        return (f"Put {categories[0]} objects into the left basket, {categories[1]} objects into the middle basket, "
                f"and {categories[2]} objects into the right basket, then reset the robot arm.")
    return None

# ARX X5A training axes. Both arms share a serial chain with local Z revolute
# joints. The supervised point is link6, not the gripper TCP 158 mm beyond it.
ORIGINS = np.array([[0, 0, .0605], [.02, 0, .04], [-.264, 0, 0], [.245, .056, 0],
                    [.06775, .0865, .0005], [.02895, 0, .0865]])
ROTATIONS = Rotation.from_euler("xyz", [
    [0, 0, 0], [-np.pi/2, 0, 0], [-3.1415853071795863, 0, 0], [0, 0, 0],
    [np.pi/2, 0, 0], [np.pi/2, 7.3464102068933644e-6, np.pi/2],
]).as_matrix()


def camera_eef20(qpos, camera):
    arms = qpos.reshape(-1, 7)
    xyz = np.tile([[0, .3, 0], [0, -.3, 0]], (len(qpos), 1))
    rotation = np.eye(3)
    for i, (offset, axes) in enumerate(zip(ORIGINS, ROTATIONS)):
        xyz += rotation @ offset
        rotation = rotation @ axes @ Rotation.from_euler("z", arms[:, i:i + 1]).as_matrix()
    xyz = xyz @ camera[:3, :3].T + camera[:3, 3]
    rotation = camera[:3, :3] @ rotation
    return np.column_stack((xyz, rotation[:, :, 0], rotation[:, :, 1],
                            arms[:, 6].clip(0, 1))).reshape(-1, 20).astype(np.float32)


def labels(state, commands, times, anchor, camera, normalizer, interface):
    # Command i targets the next observation. Interpolate joints before FK.
    clock = np.r_[times, times[-1] + 1 / interface["control_hz"]]
    requested = times[anchor] + np.arange(1, interface["chunk_size"] + 1) / interface["action_hz"]
    upper = clock.searchsorted(requested).clip(1, len(times))
    lower = upper - 1
    w = ((requested - clock[lower]) / (clock[upper] - clock[lower])).clip(0, 1).astype(np.float32)[:, None]
    values = np.concatenate((state[:1], commands))
    future = values[lower] * (1 - w) + values[upper] * w
    eef = normalizer.normalize(camera_eef20(np.vstack((state[anchor], future)), camera))
    return sequence_labels(eef, requested <= clock[-1])


def history_rows(times, anchor, rng, probability, interface):
    now = times[anchor]
    history = interface["history"]
    offsets = np.arange(-history["frames"], 0) * history["stride"] / interface["control_hz"]
    rows, pad = time_window(times, now + offsets)
    oldest = times.searchsorted(now + offsets[0])
    rows = np.unique(np.maximum(rows[~pad & (rows < anchor)], oldest))
    if not probability:
        return rows
    for i, row in enumerate(rows):
        draw = rng.random()
        if draw < probability:
            shifted = row + (-1 if draw < probability / 2 else 1)
            lower = rows[i - 1] + 1 if i else oldest
            upper = rows[i + 1] if i + 1 < len(rows) else anchor
            if lower <= shifted < upper:
                rows[i] = shifted
    return rows


def jitter(video, history, cfg, rng):
    if not cfg["enabled"] or rng.random() >= cfg["p"]:
        return video, history
    factors = {k: rng.uniform(1 - cfg[k], 1 + cfg[k]) for k in ("brightness", "contrast", "saturation", "gamma")}
    order = [*rng.permutation(["brightness", "contrast", "saturation"]), "gamma"]

    def transform(frames):
        x = torch.from_numpy(frames).permute(0, 3, 1, 2)
        for name in order:
            x = getattr(TF, "adjust_" + name)(x, factors[name])
        return x.permute(0, 2, 3, 1).contiguous().numpy()

    return transform(video), list(transform(np.stack(history))) if history else []


def normalized(text):
    return " ".join(text.split()).casefold().rstrip(" .;,:!?")


class Dataset(BaseDataset):
    def __init__(self, path, config):
        super().__init__(path, config)
        self.planner_only = config.get("stage") == "planner"
        self.reader = LeRobotReader(self.path, uniform_timestamps=False)
        if self.reader.fps != self.interface["control_hz"]:
            raise ValueError(f"Unexpected robodojo frame rate: {self.reader.fps} Hz")
        self.episodes = self.reader.episodes
        self.rewrite = {}
        for task, probability in self.cfg.get("instruction_augmentation", {}).items():
            if task not in TASK_INSTRUCTIONS or type(probability) not in (int, float) or not 0 <= probability <= 1:
                raise ValueError(f"Invalid instruction augmentation: {task}={probability}")
            self.rewrite[TASK_INSTRUCTIONS[task]] = (task, probability)
        if not self.episodes or any(len(ep["tasks"]) != 1 for ep in self.episodes):
            raise ValueError("Expected one task instruction per episode")
        self.ends = np.cumsum([ep["length"] for ep in self.episodes])
        self.length = int(self.ends[-1])
        if not self.planner_only:
            self.camera = np.asarray(self.cfg["base_to_camera"])
            weights = self.cfg["task_weights"]
            self.cdf = np.cumsum([weights.get(ep["tasks"][0], 1.) for ep in self.episodes])

    @lru_cache(maxsize=8)
    def trajectory(self, index):
        columns = ["episode_index", "timestamp", "subtask_text"]
        if not self.planner_only:
            columns.extend(["observation.state", "action"])
        data = self.reader.read_trajectory(index, columns)
        times = data["timestamp"]
        times = (times - times[0]).astype(np.float64)
        if (not np.all(data["episode_index"] == index)
                or not np.isfinite(times).all() or not np.all(np.diff(times) > 0)):
            raise ValueError(f"Invalid RoboDojo episode or timestamps: {index}")
        data["timestamp"] = times
        if self.planner_only:
            return data

        state, commands = data["observation.state"], data["action"]
        if (state.shape != commands.shape or state.shape != (len(times), 14)
                or not np.isfinite(state).all() or not np.isfinite(commands).all()
                or not np.allclose(commands[:-1], state[1:], atol=1e-5, rtol=0)):
            raise ValueError(f"Invalid RoboDojo trajectory or next-observation alignment: episode {index}")
        data["cdf"] = start_density(times, gripper_core(commands[:, [6, 13]]), self.interface)
        return data

    def sample(self, index, anchor, rng=None):
        instruction = self.episodes[index]["tasks"][0]
        data = self.trajectory(index)
        times, tasks = data["timestamp"], data["subtask_text"]
        cfg = self.cfg
        task = tasks[anchor]
        if not isinstance(task, str) or not normalized(task):
            raise ValueError(f"Missing subtask_text: episode {index}, frame {anchor}")
        previous = tasks[max(0, anchor - cfg["lookback_frames"])]
        changed = bool(normalized(previous or "")) and normalized(previous) != normalized(task)
        if self.planner_only:
            frames = np.array([anchor])
            pad = np.array([False])
        else:
            frames, pad = time_window(times, times[anchor] + np.arange(cfg["video_frames"]) / cfg["video_fps"])
        probability = cfg["history_jitter_probability"] if rng is not None else 0
        past = history_rows(times, anchor, rng, probability, self.interface)
        if rng is not None and "full_history_probability" in cfg and rng.random() >= cfg["full_history_probability"]:
            # Uniformly request 0..19 recent frames, clipped by the actual episode history.
            count = rng.integers(self.interface["history"]["frames"])
            past = past[-count:] if count else past[:0]
        views = self.reader.read_views(index, camera_rows(CAMERAS, frames, past))
        video, history = video_and_history(views, len(frames))
        if rng is not None:
            video, history = jitter(video, history, cfg["color_jitter"], rng)
            if instruction in self.rewrite:
                name, probability = self.rewrite[instruction]
                if rng.random() < probability:
                    instruction = compose_instruction(name, tasks) or instruction
        sample = TrainingSample(
            lang=instruction, subtask=task.strip(), subtask_changed=changed,
            video=video, video_pad=pad, memory_images=history,
            memory_times=(times[past] - times[anchor]).tolist(),
        )
        if not self.planner_only:
            sample.update(labels(data["observation.state"], data["action"], times, anchor,
                                 self.camera, self.state_normalizer, self.interface))
        return sample

    def __getitem__(self, index) -> TrainingSample:
        rng = np.random.default_rng([self.seed, int(index)])
        if self.planner_only:
            frame = int(index) % self.length
            episode = self.ends.searchsorted(frame, side="right")
            anchor = frame - (self.ends[episode - 1] if episode else 0)
            return self.sample(episode, anchor, rng)
        episode = self.cdf.searchsorted(rng.random() * self.cdf[-1], side="right")
        cdf = self.trajectory(episode)["cdf"]
        anchor = rng.integers(self.episodes[episode]["length"])
        if anchor < len(cdf):
            anchor = cdf.searchsorted(rng.random() * cdf[-1], side="right")
        return self.sample(episode, anchor, rng)


# Adapted from VPP2 critical_phase_sampling (MIT; see assets/LICENSE.VPP2).
def gripper_core(openings):
    """Union of stable opening/closing transitions in raw command-row coordinates."""
    if (
        openings.ndim != 2
        or openings.shape[1] != 2
        or not np.isfinite(openings).all()
        or (openings.min() < -0.01 or openings.max() > 1.01)
    ):
        raise ValueError("Expected finite left/right native opening fractions")
    core = np.zeros(len(openings), dtype=bool)
    for arm in openings.T:
        smooth = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(arm, 1, mode="edge"), 3), axis=1)
        delta = np.diff(smooth)
        active = np.flatnonzero(abs(delta) >= 0.002)
        if not len(active):
            continue
        cuts = (np.diff(active) > 4) | (np.diff(np.sign(delta[active])) != 0)
        for group in np.split(active, np.flatnonzero(cuts) + 1):
            start, end = group[0], group[-1] + 2
            if (
                start >= 2
                and end + 2 <= len(arm)
                and abs(smooth[end - 1] - smooth[start]) >= 0.10
                and np.ptp(smooth[start - 2 : start + 1]) <= 0.025
                and np.ptp(smooth[end - 1 : end + 2]) <= 0.025
            ):
                core[start:end] = True
    return core


def start_density(times, core, interface):
    """Score only full action windows, preserving each padded start's original mass."""
    # action[i] targets observation i+1.
    action_times = np.r_[times, times[-1] + 1 / interface["control_hz"]]
    action_core = np.r_[False, core]
    steps, fps = interface["chunk_size"], interface["action_hz"]
    starts = times[times + steps / fps <= action_times[-1]]

    def coverage(offsets):
        query = starts[:, None] + offsets
        # Core is a half-open interval of command times, held until the next timestamp.
        rows = np.searchsorted(action_times, query, side="right") - 1
        return action_core[rows].mean(axis=1)

    scores = coverage(np.arange(1, steps + 1) / fps)
    # The EEF20 decoder emits model command zero at control tick zero.
    early = coverage(1 / fps + np.arange(interface["execute_steps"]) / interface["control_hz"])
    density = np.ones(len(starts))
    if len(scores) and np.ptp(scores) > 0:
        delta = scores / scores.mean() - 1
        rho = min(0.5, (3.0 - 1) / delta.max())
        if delta @ early >= 0:  # VPP2 prefix protection on the deployed control clock
            density += rho * delta
    return density.cumsum()
