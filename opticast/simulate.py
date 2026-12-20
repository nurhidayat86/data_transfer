"""Replay the damage an HDMI capture card and OBS introduce.

The source picture is cropped a little, given a slight keystone, blurred,
pushed through a gamma and a per-channel color cast, letterboxed into another
resolution, and then held or blended the way a different frame rate does.
A second OpenCV encode stands in for the OBS recording.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from opticast.video import write_video


@dataclass(frozen=True)
class CaptureSettings:
    width: int = 1280
    height: int = 720
    gamma: float = 1.35
    black_lift: float = 16.0
    blur: float = 0.9
    crop: float = 0.012
    color_bias: tuple[float, float, float] = (12.0, -8.0, 6.0)
    perspective: float = 0.02
    copies: int = 2
    capture_fps: int = 30


DEFAULT_CAPTURE = CaptureSettings()


def degrade_image(frame: np.ndarray, settings: CaptureSettings = DEFAULT_CAPTURE) -> np.ndarray:
    image = frame
    if settings.crop > 0:
        image = _crop(image, settings.crop)
    if settings.perspective > 0:
        image = _perspective(image, settings.perspective)
    if settings.blur > 0:
        image = cv2.GaussianBlur(image, (0, 0), settings.blur)
    image = _recolor(image, settings)
    return _letterbox(image, settings.width, settings.height)


def simulate_units(
    units: Iterator[tuple[np.ndarray, int, int, int]],
    dest: Path,
    settings: CaptureSettings = DEFAULT_CAPTURE,
) -> int:
    """Turn clean display frames into one OBS-like recording."""

    def frames() -> Iterator[np.ndarray]:
        previous: np.ndarray | None = None
        previous_hold = 0
        for image, hold, _kind, _seq in units:
            degraded = degrade_image(image, settings)
            if previous is not None:
                copies = max(previous_hold, 1) * max(settings.copies, 1)
                for _ in range(copies):
                    yield previous
                yield _blend(previous, degraded)
            previous = degraded
            previous_hold = hold
        if previous is not None:
            copies = max(previous_hold, 1) * max(settings.copies, 1)
            for _ in range(copies):
                yield previous

    return write_video(
        dest,
        frames(),
        (settings.width, settings.height),
        fps=settings.capture_fps,
    )


def _crop(image: np.ndarray, fraction: float) -> np.ndarray:
    height, width = image.shape[:2]
    dy = int(height * fraction)
    dx = int(width * fraction)
    if dy <= 0 or dx <= 0 or dy * 2 >= height or dx * 2 >= width:
        return image
    return image[dy : height - dy, dx : width - dx]


def _perspective(image: np.ndarray, amount: float) -> np.ndarray:
    height, width = image.shape[:2]
    src = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    dx = width * amount
    dy = height * amount
    dst = np.float32(
        [
            [dx, dy * 0.35],
            [width - 1 - dx * 0.45, dy],
            [width - 1 - dx * 0.7, height - 1 - dy * 0.4],
            [dx * 0.55, height - 1 - dy * 0.8],
        ]
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (width, height), borderValue=(0, 0, 0))


def _recolor(image: np.ndarray, settings: CaptureSettings) -> np.ndarray:
    pixels = image.astype(np.float32)
    bias = np.array(settings.color_bias, np.float32).reshape(1, 1, 3)
    pixels = np.clip(pixels + bias, 0, 255)
    pixels = 255.0 * np.power(pixels / 255.0, settings.gamma)
    pixels += settings.black_lift
    return np.clip(pixels, 0, 255).astype(np.uint8)


def _letterbox(image: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(out_w / width, out_h / height)
    new_w = min(out_w, max(1, int(width * scale)))
    new_h = min(out_h, max(1, int(height * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
    canvas = np.zeros((out_h, out_w, 3), np.uint8)
    left = (out_w - new_w) // 2
    top = (out_h - new_h) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


def _blend(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return ((a.astype(np.float32) + b.astype(np.float32)) * 0.5).astype(np.uint8)
