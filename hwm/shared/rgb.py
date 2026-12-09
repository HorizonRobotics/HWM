import cv2
import numpy as np


def head_view(rgb):
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected an HWC uint8 RGB image")
    h, w = rgb.shape[:2]
    unit = max((w + 4) // 5, (h + 3) // 4)
    dx, dy = 5 * unit - w, 4 * unit - h
    padded = cv2.copyMakeBorder(rgb, dy // 2, dy - dy // 2, dx // 2, dx - dx // 2, cv2.BORDER_CONSTANT, value=0)
    return cv2.resize(padded, (320, 256))


def mosaic(views):
    import torch
    from torch.nn.functional import interpolate

    if len(views) != 3:
        raise ValueError("Expected left, wrist and right RGB cameras")
    rows = []
    for i, view in enumerate(views):
        x = 2.0 * (head_view(view).astype(np.float32) / 255.0) - 1.0
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]
        rows.append(interpolate(x, size=((256, 320) if i == 0 else (128, 160)), mode="bilinear",
                                align_corners=False, antialias=True))
    canvas = torch.cat([rows[0], torch.cat(rows[1:], dim=-1)], dim=-2)[0]
    return ((canvas.permute(1, 2, 0).numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
