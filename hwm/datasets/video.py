# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read RGB frames by presentation timestamp or sequential frame number."""
import av
import numpy as np


def decode(source, ticks, fps=None):
    """Use frame numbers for sequential streams and timestamps for seekable MP4s."""
    wanted = set(ticks)
    frames = {}
    with av.open(source) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        if fps is not None:
            container.seek(int(min(wanted) / fps / stream.time_base), stream=stream, backward=True)
        for tick, frame in enumerate(container.decode(stream)):
            if fps is not None:
                tick = round(float(frame.pts * stream.time_base) * fps)
            if tick in wanted:
                frames[tick] = frame.to_ndarray(format="rgb24")
            if len(frames) == len(wanted):
                break
    if frames.keys() != wanted:
        raise ValueError(f"Missing video frames in {source}: {sorted(wanted - frames.keys())}")
    return np.stack([frames[i] for i in ticks])
