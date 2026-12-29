# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

# (height, width): one full-width head view above two half-width wrists.
HEAD_SIZE = (256, 320)
WRIST_SIZE = tuple(size // 2 for size in HEAD_SIZE)
MOSAIC_SIZE = (HEAD_SIZE[0] + WRIST_SIZE[0], HEAD_SIZE[1])


def check_history_images(images):
    """History contains resized primary views, not full camera mosaics."""
    if any(not isinstance(im, np.ndarray) or im.shape != (*HEAD_SIZE, 3) or im.dtype != np.uint8 for im in images):
        raise ValueError("Invalid historical RGB frame")


def resize_with_padding(rgb):
    """Pad an RGB view to 5:4 and resize it to 320 × 256 without cropping."""
    import cv2

    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected an HWC uint8 RGB image")
    h, w = rgb.shape[:2]
    unit = max((w + 4) // 5, (h + 3) // 4)
    dx, dy = 5 * unit - w, 4 * unit - h
    padded = cv2.copyMakeBorder(rgb, dy // 2, dy - dy // 2, dx // 2, dx - dx // 2, cv2.BORDER_CONSTANT, value=0)
    return cv2.resize(padded, HEAD_SIZE[::-1])


def mosaic(views):
    import torch
    from torch.nn.functional import interpolate

    if len(views) == 2:
        views = [*views, np.zeros_like(views[0])]
    if len(views) != 3:
        raise ValueError("Expected two or three RGB cameras")
    rows = []
    for i, view in enumerate(views):
        x = 2.0 * (resize_with_padding(view).astype(np.float32) / 255.0) - 1.0
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]
        rows.append(interpolate(x, size=HEAD_SIZE if i == 0 else WRIST_SIZE, mode="bilinear",
                                align_corners=False, antialias=True))
    canvas = torch.cat([rows[0], torch.cat(rows[1:], dim=-1)], dim=-2)[0]
    return ((canvas.permute(1, 2, 0).numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
