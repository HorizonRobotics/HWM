# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read JPEG observation windows directly from HDF5 demonstrations."""
import cv2
import h5py
import numpy as np


def read_views(path, requests, key, *, start=0, prepare=None):
    """Decode each requested JPEG once, preserving duplicate and out-of-order rows."""
    clips = []
    with h5py.File(path, "r") as source:
        for camera, rows in requests:
            stream = source[key.format(camera=camera)]
            images = {}
            for row in np.unique(rows):
                data = stream[int(row) + start]
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"Invalid JPEG in {path}, camera {camera}, row {int(row) + start}")
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                images[row] = prepare(camera, rgb) if prepare else rgb
            clips.append(np.stack([images[row] for row in rows]))
    return clips
