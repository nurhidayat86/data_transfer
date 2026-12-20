"""Read and write transfer videos with OpenCV.

The file you play is MPEG-4 in an MP4, which VLC can show full screen. An AVI
is written as Motion JPEG. Recordings exported from OBS are read the same way,
so a separate ffmpeg install is not required.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from opticast.errors import OpticastError


def probe_size(path: Path) -> tuple[int, int]:
    if not path.is_file():
        raise OpticastError(f'No video at {path}.')
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise OpticastError(f'Could not open {path}.')
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    if width <= 0 or height <= 0:
        raise OpticastError(f'{path} has an empty video stream.')
    return width, height


def write_video(
    path: Path,
    frames: Iterator[np.ndarray],
    size: tuple[int, int],
    fps: int,
) -> int:
    width, height = size
    if width % 2 or height % 2:
        raise OpticastError('Video width and height must be even.')
    if fps < 1:
        raise OpticastError('Video frame rate must be at least 1.')
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), _fourcc(path), float(fps), (width, height))
    if not writer.isOpened():
        writer.release()
        raise OpticastError(f'OpenCV could not create {path}.')
    count = 0
    try:
        for frame in frames:
            if frame.ndim != 3 or frame.shape[0] != height or frame.shape[1] != width or frame.shape[2] != 3:
                raise OpticastError(
                    f'Frame {count} is {frame.shape[1]}x{frame.shape[0]}, expected {width}x{height}.'
                )
            rgb = np.ascontiguousarray(frame, dtype=np.uint8)
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            count += 1
    finally:
        writer.release()
    if count == 0:
        path.unlink(missing_ok=True)
        raise OpticastError('There were no frames to write.')
    return count


def iter_video_frames(path: Path) -> Iterator[np.ndarray]:
    if not path.is_file():
        raise OpticastError(f'No video at {path}.')
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise OpticastError(f'Could not open {path}.')
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield _to_rgb(frame)
    finally:
        capture.release()


def _fourcc(path: Path) -> int:
    if path.suffix.lower() == '.avi':
        return cv2.VideoWriter_fourcc(*'MJPG')
    return cv2.VideoWriter_fourcc(*'mp4v')


def _to_rgb(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
