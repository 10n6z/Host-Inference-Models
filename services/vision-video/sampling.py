"""Bounded PyAV decode for vision-video: probe, sample at <=30 fps, seek one frame.

Bounds are read from container metadata before any frame is decoded. Sampled
frames stay in memory; nothing is written to disk.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import av
from PIL import Image

MAX_DURATION_S = 120.0
ALLOWED_CODECS = frozenset({"h264", "hevc", "vp8", "vp9", "av1"})
LONG_SIDE = 640
MAX_NOMINAL_FPS = 120  # above this a container's frame rate is a time base, not a rate
PTS_SLACK_S = 0.001  # container timestamp rounding


class VideoError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code


def _too_long() -> VideoError:
    return VideoError(413, "VIDEO_TOO_LONG", f"video is longer than {MAX_DURATION_S:.0f} s")


@dataclass(frozen=True)
class VideoInfo:
    duration_s: float | None
    fps: float
    nominal_fps: float
    width: int
    height: int
    codec: str


def _open(path: Path):
    try:
        container = av.open(str(path))
    except av.FFmpegError as exc:
        raise VideoError(422, "UNDECODABLE_VIDEO", "the file can't be decoded as video") from exc
    if not container.streams.video:
        container.close()
        raise VideoError(422, "UNDECODABLE_VIDEO", "the file has no video stream")
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    return container, stream


def _probe(container, stream) -> VideoInfo:
    codec = stream.codec_context.codec.canonical_name
    if codec not in ALLOWED_CODECS:
        raise VideoError(415, "UNSUPPORTED_CODEC", f"codec '{codec}' is not one of {sorted(ALLOWED_CODECS)}")
    if container.duration is not None:
        duration = container.duration / av.time_base
    elif stream.duration is not None and stream.time_base is not None:
        duration = float(stream.duration * stream.time_base)
    else:
        duration = None  # some WebM files carry none; the decode loop enforces the bound instead
    if duration is not None and duration > MAX_DURATION_S:
        raise _too_long()
    rate = stream.average_rate or stream.guessed_rate
    if not rate or not stream.width or not stream.height:
        raise VideoError(422, "UNDECODABLE_VIDEO", "the video stream has no frame rate or size")
    nominal = stream.guessed_rate
    nominal_fps = float(nominal) if nominal and nominal <= MAX_NOMINAL_FPS else float(rate)
    return VideoInfo(duration, float(rate), nominal_fps, stream.width, stream.height, codec)


def probe(path: Path) -> VideoInfo:
    container, stream = _open(path)
    with container:
        return _probe(container, stream)


def _scaled_size(width: int, height: int) -> tuple[int, int]:
    scale = min(1.0, LONG_SIDE / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def sample_frames(path: Path, sample_fps: float, max_frames: int) -> Iterator[tuple[int, float, Image.Image]]:
    """Yield (pts, seconds from the stream start, RGB frame with a long side of at
    most 640 px) for native frames at most sample_fps apart: a frame is kept when
    it reaches the next 1/sample_fps slot, so a slower stretch keeps every frame
    and no frame is used twice."""
    container, stream = _open(path)
    with container:
        info = _probe(container, stream)
        size = _scaled_size(info.width, info.height)
        start = stream.start_time or 0
        interval = 1.0 / sample_fps
        next_slot = 0.0
        kept = 0
        try:
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                ts = float((frame.pts - start) * stream.time_base)
                if ts > MAX_DURATION_S:
                    raise _too_long()
                if ts < next_slot - PTS_SLACK_S:
                    continue
                yield frame.pts, ts, frame.to_image(width=size[0], height=size[1])
                kept += 1
                if kept >= max_frames:
                    return
                next_slot = (math.floor((ts + PTS_SLACK_S) / interval) + 1) * interval
        except av.FFmpegError as exc:
            raise VideoError(422, "UNDECODABLE_VIDEO", "the video can't be decoded") from exc


def frame_png(path: Path, pts: int) -> bytes | None:
    """PNG, at source resolution, of the first frame at or after pts; None past the end."""
    container, stream = _open(path)
    with container:
        try:
            container.seek(pts, stream=stream, backward=True, any_frame=False)
            for frame in container.decode(stream):
                if frame.pts is not None and frame.pts >= pts:
                    buffer = io.BytesIO()
                    frame.to_image().save(buffer, format="PNG")
                    return buffer.getvalue()
        except av.FFmpegError as exc:
            raise VideoError(422, "UNDECODABLE_VIDEO", "the video can't be decoded") from exc
    return None
