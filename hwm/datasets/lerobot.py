# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read LeRobot v2.1 episodes and v3.0 shared trajectory and video shards."""
import json
import os
from functools import cached_property, lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import Path as ZipPath, ZipFile

import numpy as np
import pyarrow.parquet as pq

from .video import decode


def jsonl(path):
    with path.open() as lines:
        for line in lines:
            if line.strip():
                yield json.loads(line)


class LeRobotReader:
    """Resolve episode records from a directory or a per-episode v2.1 ZIP archive.

    Metadata is lazy so a benchmark can provide its own subset of episode records
    with explicit data_path and video_paths instead of a complete episode index.
    """

    def __init__(self, path, *, archive_root=None, episodes=None, uniform_timestamps=True):
        self.path = Path(path)
        self.archive_root = archive_root
        self.uniform_timestamps = uniform_timestamps
        if episodes is not None:
            self.episodes = list(episodes)
        self.info = json.loads(self._file("meta/info.json").read_bytes())
        self.version = self.info.get("codebase_version", "v2.1" if archive_root else None)
        self.fps = self.info["fps"]
        if self.version not in ("v2.1", "v3.0"):
            raise ValueError(f"Expected LeRobot v2.1 or v3.0 data in {path}")
        if archive_root and self.version != "v2.1":
            raise ValueError("Only per-episode LeRobot v2.1 archives are supported")

    @lru_cache(maxsize=1)
    def _archive(self, pid):
        # A forked DataLoader worker needs its own file position.
        return ZipFile(self.path)

    def _file(self, name):
        if self.archive_root:
            return ZipPath(self._archive(os.getpid()), f"{self.archive_root}/{name}")
        return self.path / name

    @cached_property
    def tasks(self):
        if self.version == "v2.1":
            return {r["task_index"]: r["task"] for r in jsonl(self._file("meta/tasks.jsonl"))}
        rows = pq.read_table(self.path / "meta/tasks.parquet").to_pylist()
        return {r["task_index"]: r["__index_level_0__"] for r in rows}

    @cached_property
    def episodes(self):
        if self.version == "v2.1":
            rows = list(jsonl(self._file("meta/episodes.jsonl")))
        else:
            paths = sorted(self.path.glob("meta/episodes/*/*.parquet"))
            rows = sorted((r for p in paths for r in pq.read_table(p).to_pylist()), key=lambda r: r["episode_index"])
        if [r["episode_index"] for r in rows] != list(range(self.info["total_episodes"])):
            raise ValueError(f"Incomplete LeRobot episode index in {self.path}")
        return rows

    @cached_property
    def _by_index(self):
        records = {row["episode_index"]: row for row in self.episodes}
        if len(records) != len(self.episodes):
            raise ValueError(f"Duplicate episode index in {self.path}")
        return records

    def _location(self, index, camera=None):
        """Return a trajectory or video file and the episode's starting frame."""
        episode = self._by_index[index]
        template = "data_path" if camera is None else "video_path"
        if self.version == "v2.1":
            # A release manifest may supply explicit paths instead of the default templates.
            if camera is None and "data_path" in episode:
                name = episode["data_path"]
            elif camera is not None and "video_paths" in episode:
                name = episode["video_paths"][camera]
            else:
                name = self.info[template].format(episode_chunk=index // self.info["chunks_size"],
                                                  episode_index=index, video_key=camera)
            return self._file(name), 0
        if camera is not None and camera not in self.info["features"]:
            raise ValueError(f"Missing camera {camera} in {self.path}")
        key = "data" if camera is None else "videos/" + camera
        name = self.info[template].format(chunk_index=episode[key + "/chunk_index"],
                                          file_index=episode[key + "/file_index"], video_key=camera)
        start = 0 if camera is None else round(episode[key + "/from_timestamp"] * self.fps)
        return self.path / name, start

    def read_trajectory(self, episode_index, columns=("observation.state", "action", "timestamp", "task_index")):
        """Return read-only NumPy columns in frame order, always including frame_index."""
        keys = tuple(dict.fromkeys(("frame_index", *columns)))
        return self._trajectory(episode_index, keys).copy()

    @lru_cache(maxsize=8)
    def _trajectory(self, index, keys):
        path, _ = self._location(index)
        if self.version == "v3.0":
            table = pq.read_table(path, columns=list(keys), filters=[("episode_index", "=", index)]).sort_by("frame_index")
        else:
            source = BytesIO(path.read_bytes()) if self.archive_root else path
            table = pq.read_table(source, columns=list(keys))
        result = {}
        for key in keys:
            column = table[key]
            if key in ("observation.state", "action"):
                values = np.asarray(column.to_pylist(), dtype=np.float32)
            else:
                values = column.to_numpy()
            values.setflags(write=False)
            result[key] = values
        frames = result["frame_index"]
        if not np.array_equal(frames, np.arange(self._by_index[index]["length"])):
            raise ValueError(f"Incomplete LeRobot episode {index} in {path}")
        if self.uniform_timestamps and "timestamp" in result:
            if not np.allclose(result["timestamp"], frames / self.fps, rtol=0, atol=1e-5):
                raise ValueError(f"Misaligned timestamps in episode {index} of {path}")
        return result

    def read_views(self, episode_index, requests):
        """Read a sequence of (camera, frame indices) requests in order."""
        return [self.read_video(episode_index, camera, rows) for camera, rows in requests]

    def read_video(self, episode_index, camera, rows):
        """Return uint8 RGB frames in the requested episode-relative order."""
        rows = np.asarray(rows)
        length = self._by_index[episode_index]["length"]
        if rows.ndim != 1 or not rows.size or not np.issubdtype(rows.dtype, np.integer):
            raise ValueError("Expected a nonempty vector of frame indices")
        if rows.min() < 0 or rows.max() >= length:
            raise IndexError(f"Frame outside episode {episode_index} of length {length}")
        path, start = self._location(episode_index, camera)
        if self.archive_root:
            return decode(BytesIO(path.read_bytes()), rows)
        return decode(str(path), start + rows.astype(np.int64, copy=False), self.fps)
