"""Bounded PyAV decode for vision-video: probe, sample at <=30 fps, seek one frame.

Bounds are read from container metadata before any frame is decoded. Sampled
frames stay in memory; nothing is written to disk.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import av
from PIL import Image

MAX_DURATION_S = 120.0
ALLOWED_CODECS = frozenset({"h264", "hevc", "vp8", "vp9", "av1"})
LONG_SIDE = 640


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
    width: int
    height: int
    codec: str


def plan_sampling(source_fps: float, sample_fps: float) -> float:
    """effective_fps: never above the request or the source. Sampled frame N is
    the first frame at or after N / effective_fps seconds, so ts = index / effective_fps."""
    return min(sample_fps, source_fps)


def _slot_pts(stream, start: int, fps: float, ts: float) -> float:
    """Lowest pts of the frame that shows ts seconds from the first frame: half a
    native frame of slack absorbs rounding in the container's timestamps."""
    return start + int(ts / stream.time_base) - 0.5 / fps / stream.time_base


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
    return VideoInfo(duration, float(rate), stream.width, stream.height, codec)


def probe(path: Path) -> VideoInfo:
    container, stream = _open(path)
    with container:
        return _probe(container, stream)


def _scaled_size(width: int, height: int) -> tuple[int, int]:
    scale = min(1.0, LONG_SIDE / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def sample_frames(path: Path, sample_fps: float, max_frames: int) -> Iterator[tuple[int, Image.Image]]:
    """Yield (sampled index, RGB frame with a long side of at most 640 px)."""
    container, stream = _open(path)
    with container:
        info = _probe(container, stream)
        effective_fps = plan_sampling(info.fps, sample_fps)
        size = _scaled_size(info.width, info.height)
        start = stream.start_time or 0
        index = 0
        try:
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                if (frame.pts - start) * stream.time_base > MAX_DURATION_S:
                    raise _too_long()
                image = None
                while frame.pts >= _slot_pts(stream, start, info.fps, index / effective_fps):
                    if image is None:
                        image = frame.to_image(width=size[0], height=size[1])
                    yield index, image
                    index += 1
                    if index >= max_frames:
                        return
        except av.FFmpegError as exc:
            raise VideoError(422, "UNDECODABLE_VIDEO", "the video can't be decoded") from exc


def frame_png(path: Path, ts: float) -> bytes | None:
    """PNG, at source resolution, of the first frame at or after ts seconds from the
    first frame; None past the end."""
    container, stream = _open(path)
    with container:
        info = _probe(container, stream)
        start = stream.start_time or 0
        target = _slot_pts(stream, start, info.fps, ts)
        try:
            container.seek(int(target), stream=stream, backward=True, any_frame=False)
            for frame in container.decode(stream):
                if frame.pts is not None and frame.pts >= target:
                    buffer = io.BytesIO()
                    frame.to_image().save(buffer, format="PNG")
                    return buffer.getvalue()
        except av.FFmpegError as exc:
            raise VideoError(422, "UNDECODABLE_VIDEO", "the video can't be decoded") from exc
    return None
