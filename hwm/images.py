from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as tvf

from hwm.pixels import to_pil_preserve


# Image/array processing.
WO_VIRTUAL_CAMERA_ASPECT = (5, 4)
WO_VIRTUAL_CAMERA_VIEW_WH = (320, 256)
ASPECT_PAD_RESIZE_VERSION = "aspect_pad_resize_v1"
IMAGE_PREPROCESSING_MODES = ("direct_resize", ASPECT_PAD_RESIZE_VERSION)
# PIL/config use width, height; arrays use height, width.
COMPOSITE_SIZE = (320, 384)


def aspect_pad_widths(
    image_shape: Sequence[int], target_aspect: Sequence[float]
) -> tuple[int, int, int, int]:
    """Return symmetric left/top/right/bottom padding, without cropping."""
    if len(target_aspect) != 2:
        raise ValueError("target_aspect must contain width and height")
    aspect_width, aspect_height = (float(value) for value in target_aspect)
    if aspect_width <= 0 or aspect_height <= 0:
        raise ValueError("target_aspect values must be positive")
    height, width = image_shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError(f"image dimensions must be positive: {image_shape}")
    if aspect_width.is_integer() and aspect_height.is_integer():
        aspect_width_int = int(aspect_width)
        aspect_height_int = int(aspect_height)
        unit = max(
            (width + aspect_width_int - 1) // aspect_width_int,
            (height + aspect_height_int - 1) // aspect_height_int,
        )
        canvas_width = unit * aspect_width_int
        canvas_height = unit * aspect_height_int
    elif width / height >= aspect_width / aspect_height:
        canvas_width = width
        canvas_height = int(np.ceil(width * aspect_height / aspect_width))
    else:
        canvas_height = height
        canvas_width = int(np.ceil(height * aspect_width / aspect_height))
    pad_width = canvas_width - width
    pad_height = canvas_height - height
    left = pad_width // 2
    top = pad_height // 2
    return left, top, pad_width - left, pad_height - top


class AspectPadResize:
    """Symmetrically zero-pad an image to an aspect ratio, then resize it."""

    def __init__(
        self,
        output_size: Sequence[int] = WO_VIRTUAL_CAMERA_VIEW_WH,
        target_aspect: Sequence[float] = WO_VIRTUAL_CAMERA_ASPECT,
    ) -> None:
        if len(output_size) != 2:
            raise ValueError("output_size must contain width and height")
        self.output_size = tuple(int(value) for value in output_size)
        if any(value <= 0 for value in self.output_size):
            raise ValueError("output_size values must be positive")
        self.target_aspect = tuple(float(value) for value in target_aspect)

    def transform(self, image: np.ndarray, intrinsic=None) -> np.ndarray:
        del intrinsic  # Compatible with the source deployment preprocessor interface.
        values = np.asarray(image)
        if values.ndim not in (2, 3):
            raise ValueError(f"image must be HxW or HxWxC, got {values.shape}")
        left, top, right, bottom = aspect_pad_widths(values.shape, self.target_aspect)
        padded = cv2.copyMakeBorder(
            values, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0
        )
        return cv2.resize(np.ascontiguousarray(padded), self.output_size)


def _to_chw_float(image: Image.Image | np.ndarray) -> torch.Tensor:
    array = np.array(
        image.convert("RGB") if isinstance(image, Image.Image) else image, copy=True
    )
    if array.ndim != 3 or array.shape[-1] not in (1, 3, 4):
        raise ValueError(
            f"Expected an HWC image with 1/3/4 channels, got {array.shape}"
        )
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    tensor = torch.from_numpy(array[..., :3]).permute(2, 0, 1).to(torch.float32)
    if tensor.numel() and float(tensor.max()) > 1.5:
        tensor = tensor / 255.0
    return tensor.clamp_(0.0, 1.0)


def _normalize_images(images: np.ndarray) -> np.ndarray:
    """Normalize uint8/[0,255] or float/[0,1] → float32 [-1, 1]."""
    if images.shape[-1] != 3:
        raise ValueError(f"images must have 3 RGB channels, got shape {images.shape}")
    values = images.astype(np.float32, copy=False)
    if not np.all(np.isfinite(values)):
        raise ValueError("images contain non-finite (NaN/Inf) values")
    if np.issubdtype(images.dtype, np.integer) or float(values.max()) > 1.0:
        values = values / 255.0
    return 2.0 * values - 1.0


def compose_video(
    image,
    camera_layout: str,
    future_imgs=None,
    num_video_frames: int | None = None,
    *,
    camera_names: Sequence[str] | None = None,
    camera_order: Sequence[str] | None = None,
    preprocessing: str | None = None,
    quantize: bool = True,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compose camera views into contiguous video ``[C,T,H,W]`` and a padding mask.

    Parameters
    ----------
    image :
        Current camera ``image``: list of PIL images or ``[num_cam, H, W, C]`` ndarray.
    camera_layout :
        ``"horizontal"``, ``"vertical"``, or ``"mosaic"``. Mosaic puts the
        first view above two auxiliary slots and fills missing views black.
    future_imgs :
        ``[num_cam, T_future, H, W, C]`` ndarray, or a list of camera sequences
        with different resolutions when preprocessing is enabled. When *None*,
        only the current frame is used (T=1, inference path).
    num_video_frames :
        Expected total frame count.  Required when *future_imgs* is given.
    camera_names, camera_order :
        Optional source names and desired order. An explicit order names every
        camera exactly once and applies to both current and future frames.
        ``mosaic`` puts the first view above two auxiliary slots, filling absent
        slots black; it accepts one to three cameras.
    preprocessing :
        None keeps native float processing. ``direct_resize`` first resizes
        each view to 240x320; ``aspect_pad_resize_v1`` pads and resizes to 256x320.
        These options apply independently of the camera layout.
    quantize :
        Round the composed RGB to uint8 before optional normalization (default).
        False preserves float interpolation values when normalize=True.
    normalize :
        Return float32 in [-1,1] when True, or RGB uint8 when False.

    Returns
    -------
    video : ndarray ``[C,T,H,W]`` float32 in [-1,1] or uint8 in [0,255].
    video_is_pad : ndarray ``[T]`` bool.
        Initialized to False; the caller supplies episode-boundary padding.
    """
    # --- normalize current frames ---
    has_preprocessing = preprocessing is not None
    if has_preprocessing:
        if torch.is_tensor(image):
            image = image.detach().cpu().numpy()
        current = list(image)
        if not current:
            raise ValueError("At least one camera is required")
    elif isinstance(image, (list, tuple)):
        current = np.stack([np.asarray(img) for img in image])
    else:
        current = (
            image.detach().cpu().numpy()
            if torch.is_tensor(image)
            else np.asarray(image)
        )
    if not has_preprocessing:
        if current.ndim == 3:
            current = current[None]
        if current.ndim != 4:
            raise ValueError(
                f"image must be [num_cam, H, W, C] or [num_cam, C, H, W], got {current.shape}"
            )
        if current.shape[1] == 3 and current.shape[-1] != 3:
            current = current.transpose(0, 2, 3, 1)
        current = _normalize_images(current)

    indices = None
    if camera_order is not None:
        if (
            camera_names is None
            or isinstance(camera_names, str)
            or len(camera_names) != len(current)
            or any(not isinstance(name, str) or not name for name in camera_names)
            or len(set(camera_names)) != len(current)
            or isinstance(camera_order, str)
            or len(camera_order) != len(current)
            or any(not isinstance(name, str) or not name for name in camera_order)
            or len(set(camera_order)) != len(current)
            or set(camera_order) != set(camera_names)
        ):
            raise ValueError(
                "camera_order must name every input camera exactly once using camera_names"
            )
        indices = [list(camera_names).index(name) for name in camera_order]
        current = (
            [current[index] for index in indices]
            if has_preprocessing
            else current[indices]
        )

    if has_preprocessing:
        if future_imgs is None:
            camera_sequences = [[view] for view in current]
        else:
            if num_video_frames is None:
                raise ValueError(
                    "num_video_frames is required when future_imgs is provided"
                )
            if torch.is_tensor(future_imgs):
                future_imgs = future_imgs.detach().cpu().numpy()
            future = list(future_imgs)
            if len(future) != len(current):
                raise ValueError(
                    f"image cameras ({len(current)}) != future_imgs cameras ({len(future)})"
                )
            if indices is not None:
                future = [future[index] for index in indices]
            camera_sequences = [
                [view, *sequence]
                for view, sequence in zip(current, future, strict=True)
            ]
        frame_lengths = {len(sequence) for sequence in camera_sequences}
        if len(frame_lengths) != 1:
            raise ValueError(
                f"Composite camera streams must share a frame count, got {frame_lengths}"
            )
        frame_count = next(iter(frame_lengths))
        if future_imgs is not None and frame_count != num_video_frames:
            raise ValueError(
                f"current + future T ({frame_count}) != num_video_frames ({num_video_frames})"
            )
        # Keep per-frame RGB rounding before normalization: it is part of the
        # composite image contract used by both planner images and video targets.
        pixels = _compose_views(
            camera_sequences,
            camera_layout,
            preprocessing=preprocessing,
            quantize=quantize,
            normalize=normalize,
        )
        video = np.ascontiguousarray(pixels.transpose(3, 0, 1, 2))
        return video, np.zeros(frame_count, dtype=bool)

    if future_imgs is None:
        # inference: single frame
        frames = current[:, None]  # [num_cam, 1, H, W, C]
        video = _compose_views(
            frames, camera_layout, quantize=quantize, normalize=normalize
        )
        video = np.ascontiguousarray(video.transpose(3, 0, 1, 2))  # [C, 1, H, W]
        return video, np.zeros(1, dtype=bool)

    # --- normalize future frames ---
    if num_video_frames is None:
        raise ValueError("num_video_frames is required when future_imgs is provided")
    future = (
        future_imgs.detach().cpu().numpy()
        if torch.is_tensor(future_imgs)
        else np.asarray(future_imgs)
    )
    if future.ndim != 5:
        raise ValueError(
            f"future_imgs must be [num_cam, T_future, H, W, C], got {future.shape}"
        )
    future = _normalize_images(future)

    if current.shape[0] != future.shape[0]:
        raise ValueError(
            f"image cameras ({current.shape[0]}) != future_imgs cameras ({future.shape[0]})"
        )
    if current.shape[1:] != future.shape[2:]:
        raise ValueError(
            f"image frame shape {current.shape[1:]} != future_imgs frame shape {future.shape[2:]}"
        )

    if indices is not None:
        future = future[indices]
    frames = np.concatenate([current[:, None], future], axis=1)  # [num_cam, T, H, W, C]
    video = _compose_views(
        frames, camera_layout, quantize=quantize, normalize=normalize
    )
    if video.shape[0] != num_video_frames:
        raise ValueError(
            f"current + future T ({video.shape[0]}) != num_video_frames ({num_video_frames})"
        )
    video = np.ascontiguousarray(video.transpose(3, 0, 1, 2))  # [C, T, H, W]

    # video_is_pad: first frame (current) always valid.
    video_is_pad = np.zeros(num_video_frames, dtype=bool)
    return video, video_is_pad


def _compose_views(
    frames: np.ndarray | Sequence[Sequence[Image.Image | np.ndarray]],
    layout: str,
    *,
    preprocessing: str | None = None,
    quantize: bool = True,
    normalize: bool = True,
) -> np.ndarray:
    """Prepare RGB streams and compose them as ``[T,H',W',C]``.

    Native processing receives normalized float arrays. Explicit preprocessing
    receives raw camera sequences. Both share geometry and output conversion.
    """
    if preprocessing is not None and preprocessing not in IMAGE_PREPROCESSING_MODES:
        raise ValueError(f"Unknown image preprocessing: {preprocessing!r}")
    if not isinstance(quantize, bool):
        raise TypeError("quantize must be boolean")
    if len(frames) == 0:
        raise ValueError("At least one camera is required")
    if preprocessing is not None:
        composites = []
        for images in zip(*frames, strict=True):
            if preprocessing == ASPECT_PAD_RESIZE_VERSION:
                padded = [
                    AspectPadResize().transform(np.asarray(image)) for image in images
                ]
                values = _normalize_images(np.stack(padded))[:, None]
                tensors = [
                    torch.from_numpy(np.ascontiguousarray(view.transpose(0, 3, 1, 2)))
                    for view in values
                ]
                canvas = _compose_camera_tensors(tensors, layout)
                pixels = _finish_composed_video(
                    canvas, unit_range=False, quantize=quantize, normalize=normalize
                )
            else:
                tensors = [
                    tvf.resize(
                        _to_chw_float(image),
                        [240, 320],
                        interpolation=InterpolationMode.BILINEAR,
                        antialias=True,
                    ).unsqueeze(0)
                    for image in images
                ]
                canvas = _compose_camera_tensors(tensors, layout, fill_value=0.0)
                pixels = _finish_composed_video(
                    canvas, unit_range=True, quantize=quantize, normalize=normalize
                )
            composites.append(pixels[0])
        if not composites:
            raise ValueError("Composite video requires at least one frame per camera")
        return np.stack(composites, axis=0)

    tensors = [
        torch.from_numpy(np.ascontiguousarray(view.transpose(0, 3, 1, 2)))
        for view in frames
    ]
    canvas = _compose_camera_tensors(tensors, layout)
    return _finish_composed_video(
        canvas, unit_range=False, quantize=quantize, normalize=normalize
    )


def _compose_camera_tensors(
    frames: Sequence[torch.Tensor], layout: str, *, fill_value: float = -1.0
) -> torch.Tensor:
    """Apply one camera layout to ``[T,C,H,W]`` streams, returning the same axis order."""
    if not frames:
        raise ValueError("At least one camera is required")
    if layout == "mosaic":
        if not 1 <= len(frames) <= 3:
            raise ValueError(f"mosaic supports one to three cameras, got {len(frames)}")
        output = frames[0].new_full(
            (frames[0].shape[0], frames[0].shape[1], 384, 320), fill_value
        )
        slots = (((256, 320), (0, 0)), ((128, 160), (256, 0)), ((128, 160), (256, 160)))
        for frame, (size, (top, left)) in zip(frames, slots, strict=False):
            resized = F.interpolate(
                frame, size=size, mode="bilinear", align_corners=False, antialias=True
            )
            output[:, :, top : top + size[0], left : left + size[1]] = resized
        return output
    if layout not in ("horizontal", "vertical"):
        raise ValueError(f"Unsupported camera_layout {layout!r}")
    return torch.cat(list(frames), dim=3 if layout == "horizontal" else 2)


def _finish_composed_video(
    canvas: torch.Tensor, *, unit_range: bool, quantize: bool, normalize: bool
) -> np.ndarray:
    """Convert one composed [T,C,H,W] canvas, preserving each source precision boundary."""
    if unit_range and (quantize or not normalize):
        # Direct resizing historically rounds in Torch before NumPy normalization.
        values = (
            canvas.mul(255.0)
            .round()
            .clamp_(0, 255)
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .numpy()
        )
    else:
        values = canvas.permute(0, 2, 3, 1).numpy()
        if unit_range:
            values = 2.0 * values - 1.0
        if quantize or not normalize:
            values = ((values + 1.0) * 127.5).round().clip(0, 255).astype(np.uint8)
    if normalize and values.dtype == np.uint8:
        values = values.astype(np.float32) / 127.5 - 1.0
    return values


# Sample fields and metadata.


def current_images_to_pil(
    example: dict, target_size: tuple[int, int] | None = None
) -> list[Image.Image]:
    """Convert current RGB consistently for worker-side history and the planner."""
    value = example.get("image")
    if value is None:
        raise KeyError("Sample requires at least one current image")
    if isinstance(value, (list, tuple)):
        views = list(value)
    else:
        array = np.asarray(value)
        views = list(array) if array.ndim == 4 else [array]
    if not views:
        raise KeyError("Sample requires at least one current image")
    images = [to_pil_preserve(view) for view in views]
    if target_size:
        size = tuple(int(value) for value in target_size)
        images = [
            image if image.size == size else image.resize(size) for image in images
        ]
    return images
