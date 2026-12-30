"""vision-video -- uploaded-video analysis: PyAV decode -> YOLOX-S -> ByteTrack.

Contract: GPT-Lab-Sandbox docs/superpowers/specs/2026-10-27-yolox-video-analysis-design.md §4.
The gateway calls it with the tenant from the caller's JWT; the asset is a
file the gateway stored under GATEWAY_ASSETS_ROOT/<tenant>/<asset>.

    POST /videos/{asset_id}/analyze?tenant_id=...
      { "mode": "track"|"keyframes", "sample_fps": 30, "max_frames": 3600, "model": "yolox-s", "conf": 0.3 }
    GET  /videos/{asset_id}/frames/{index}?tenant_id=...   -> image/png of that sampled frame

Frames are analysed at min(30 fps, native rate), resized to a 640 px long side,
each reported at its own timestamp (ts; equal to index / effective_fps only for
constant-frame-rate video),
run through the vision-yolox runner 8 at a time, and tracked by one ByteTrack
tracker per request (trackers 2.7.2, ReID off). Boxes are in source pixels.
Only confirmed tracks are returned; frames with no detections are omitted.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Literal

import numpy as np
import supervision as sv
from fastapi import Depends, FastAPI, HTTPException, Query, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from trackers import ByteTrackTracker

from sampling import VideoError, VideoInfo, frame_png, probe, sample_frames
from vision_backend_auth import require_backend_key
from vision_common_metrics import VISION_METRICS_CONTENT_TYPE, build_vision_metrics

logger = logging.getLogger("vision-video")
logging.basicConfig(level=os.environ.get("VISION_VIDEO_LOG_LEVEL", "info").upper())

ASSETS_ROOT = Path(os.environ.get("GATEWAY_ASSETS_ROOT", "/gpt-lab/long/computer-vision/assets"))
MODEL_ID = "yolox-s"
MODEL_VERSION = "0.1.1rc0"  # the yolox_s.pth release services/vision-yolox loads
BATCH = 8
MAX_FRAMES = 3600  # 120 s x 30 fps
MAX_KEYFRAMES = 8
KEYFRAME_CHANGE = 0.15  # mean absolute grey-level difference, 0-1

app = FastAPI(title="vision-video", version="1.0.0", dependencies=[Depends(require_backend_key)])
_metrics = build_vision_metrics("vision-video")

_runner = None
_runner_lock = threading.Lock()


def _yolox_runner():
    """services/vision-yolox/main.py, loaded once by path (both services are `main`)."""
    global _runner
    with _runner_lock:
        if _runner is None:
            path = Path(__file__).resolve().parent.parent / "vision-yolox" / "main.py"
            spec = importlib.util.spec_from_file_location("vision_yolox_runner", path)
            module = importlib.util.module_from_spec(spec)
            # Registered first: pydantic resolves the runner's postponed annotations
            # (list[Detection]) through sys.modules[module.__name__].
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            module._load_model()
            _runner = module
    return _runner


def detect_batch(images, conf: float):
    """One list of runner detections (label, confidence, box) per image."""
    return _yolox_runner().detect_batch(images, conf)


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mode: Literal["track", "keyframes"] = "track"
    sample_fps: float = Field(default=30.0, gt=0, le=30)
    max_frames: int = Field(default=MAX_FRAMES, ge=1, le=MAX_FRAMES)
    model: Literal["yolox-s"] = MODEL_ID
    conf: float = Field(default=0.3, ge=0.0, le=1.0)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "vision-video", "model_name": MODEL_ID, "loaded": _runner is not None}


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=_metrics.render(), media_type=VISION_METRICS_CONTENT_TYPE)


def _not_found() -> HTTPException:
    return HTTPException(status_code=404, detail={"code": "ASSET_NOT_FOUND", "message": "Asset not found"})


def _asset_path(tenant_id: str, asset_id: str) -> Path:
    # Exactly ASSETS_ROOT/<tenant>/<asset> after resolving, so neither id can step
    # out of its directory; anything else is the same 404 as a missing asset.
    root = ASSETS_ROOT.resolve()
    path = (root / tenant_id / asset_id).resolve()
    if path.parent.parent != root or not path.is_file():
        raise _not_found()
    return path


def _sidecar(path: Path) -> Path:
    return path.with_name(f"{path.name}-video.json")


def _tracked_detections(tracker: ByteTrackTracker, detections, scale: float) -> list[dict]:
    if detections:
        boxes = [(d.box.x, d.box.y, d.box.x + d.box.width, d.box.y + d.box.height) for d in detections]
        inputs = sv.Detections(
            xyxy=np.asarray(boxes, dtype=np.float32),
            confidence=np.asarray([d.confidence for d in detections], dtype=np.float32),
            class_id=np.zeros(len(detections), dtype=int),
            data={"label": np.asarray([d.label for d in detections])},
        )
    else:
        inputs = sv.Detections.empty()  # still advances the tracker, so lost tracks age out
    tracked = tracker.update(inputs)
    out = []
    for (x0, y0, x1, y1), confidence, label, track in zip(
        tracked.xyxy, tracked.confidence, tracked.data.get("label", []), tracked.tracker_id
    ):
        if track < 0:  # not confirmed yet (minimum_consecutive_frames)
            continue
        out.append({
            "label": str(label),
            "confidence": round(float(confidence), 4),
            "box": {
                "x": round(float(x0) * scale, 1),
                "y": round(float(y0) * scale, 1),
                "width": round(float(x1 - x0) * scale, 1),
                "height": round(float(y1 - y0) * scale, 1),
            },
            "track_id": int(track) + 1,
        })
    return sorted(out, key=lambda d: d["track_id"])


def _track(sampled, request: AnalyzeRequest, info: VideoInfo, effective_fps: float) -> dict:
    tracker = ByteTrackTracker(frame_rate=effective_fps)
    frames: list[dict] = []
    batch: list[tuple[int, float, object]] = []

    def flush() -> None:
        results = detect_batch([image for _, _, image in batch], request.conf)
        for (index, ts, image), detections in zip(batch, results):
            tracked = _tracked_detections(tracker, detections, info.width / image.width)
            if tracked:
                frames.append({"index": index, "ts": round(ts, 4), "detections": tracked})
        batch.clear()

    for item in sampled:
        batch.append(item)
        if len(batch) == BATCH:
            flush()
    if batch:
        flush()
    return {"frames": frames}


def _keyframes(sampled) -> dict:
    # Frame 0, then each frame that differs from the last kept one by >= 0.15;
    # the 8 with the highest change score (frame 0 scores 1.0, so it stays first).
    kept: list[dict] = []
    last = None
    for index, ts, image in sampled:
        grey = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
        score = 1.0 if last is None else float(np.abs(grey - last).mean())
        if last is None or score >= KEYFRAME_CHANGE:
            kept.append({"index": index, "ts": round(ts, 4), "change_score": round(score, 4)})
            last = grey
    kept.sort(key=lambda k: -k["change_score"])
    return {"keyframes": kept[:MAX_KEYFRAMES]}


@app.post("/videos/{asset_id}/analyze")
def analyze(asset_id: str, request: AnalyzeRequest, tenant_id: str = Query(..., min_length=1)) -> dict:
    path = _asset_path(tenant_id, asset_id)
    started = time.perf_counter()
    with _metrics.observe_inference(MODEL_ID):
        info = probe(path)  # duration and codec bounds, before any frame is decoded
        # The tracker's rate: the request, capped at the source's nominal rate.
        effective_fps = min(request.sample_fps, info.nominal_fps)
        pts: list[int] = []

        def sampled():
            for index, (frame_pts, ts, image) in enumerate(sample_frames(path, request.sample_fps, request.max_frames)):
                pts.append(frame_pts)
                yield index, ts, image

        if request.mode == "keyframes":
            result = _keyframes(sampled())
        else:
            result = _track(sampled(), request, info, effective_fps)
    _sidecar(path).write_text(json.dumps({"pts": pts}))
    return {
        "status": "completed",
        "video": {
            "duration_s": None if info.duration_s is None else round(info.duration_s, 3),
            "fps": round(info.fps, 3),
            "width": info.width,
            "height": info.height,
            "effective_fps": round(effective_fps, 3),
            "sampled_frames": len(pts),
        },
        **result,
        "provenance": {
            "model_id": MODEL_ID,
            "model_version": MODEL_VERSION,
            "duration_ms": int((time.perf_counter() - started) * 1000),
            # cv-conda-stack.sh sets this to the card config/gpu-policy.gpu003.yaml gives
            # vision-video, after the GPU-ownership check passed for it.
            "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES") or None,
        },
    }


@app.get("/videos/{asset_id}/frames/{index}")
def frame(asset_id: str, index: int, tenant_id: str = Query(..., min_length=1)) -> Response:
    path = _asset_path(tenant_id, asset_id)
    sidecar = _sidecar(path)
    if not sidecar.is_file():
        raise _not_found()  # analyze has not run on this asset
    sampling = json.loads(sidecar.read_text())
    if not 0 <= index < len(sampling["pts"]):
        raise _not_found()
    png = frame_png(path, sampling["pts"][index])
    if png is None:
        raise _not_found()
    return Response(content=png, media_type="image/png")


@app.exception_handler(VideoError)
def _video_error_handler(_, exc: VideoError):
    return JSONResponse(status_code=exc.status, content={"code": exc.code, "message": str(exc)})


@app.exception_handler(HTTPException)
def _http_exception_handler(_, exc: HTTPException):
    detail = exc.detail if isinstance(exc.detail, dict) else {"code": "ERROR", "message": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, content=detail)
