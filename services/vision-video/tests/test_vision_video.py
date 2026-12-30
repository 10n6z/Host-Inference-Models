"""vision-video against clips synthesized with PyAV and a fake detector (no GPU, no YOLOX)."""
import importlib.util
import io
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

SERVICE_DIR = Path(__file__).resolve().parents[1]
TENANT = "tenant-a"
KEY = "backend-test-key"
SQUARE = 120  # px; moves 40 px a frame, so frames 15 apart (2 fps) never overlap


@pytest.fixture
def service(monkeypatch):
    monkeypatch.syspath_prepend(str(SERVICE_DIR.parent / "vision-common"))
    monkeypatch.syspath_prepend(str(SERVICE_DIR))
    sys.modules.pop("sampling", None)
    spec = importlib.util.spec_from_file_location("vision_video_main", SERVICE_DIR / "main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_detect_batch(images, conf):
    """The square's box, labelled person, wherever the frame has white pixels."""
    out = []
    for image in images:
        ys, xs = np.nonzero(np.asarray(image.convert("L")) > 128)
        if len(xs) == 0:
            out.append([])
            continue
        box = SimpleNamespace(x=float(xs.min()), y=float(ys.min()),
                              width=float(xs.max() - xs.min() + 1), height=float(ys.max() - ys.min() + 1))
        out.append([SimpleNamespace(label="person", confidence=0.9, box=box)])
    return out


@pytest.fixture
def assets(tmp_path):
    (tmp_path / TENANT).mkdir()
    return tmp_path


@pytest.fixture
def client(service, assets, monkeypatch):
    monkeypatch.setattr(service, "ASSETS_ROOT", assets)
    monkeypatch.setattr(service, "detect_batch", _fake_detect_batch)
    monkeypatch.delenv("BACKEND_API_KEY", raising=False)
    return TestClient(service.app)


def _square_x(i: int, width: int) -> int:
    """Bounce the square across the frame at 40 px a frame."""
    span = width - SQUARE
    x = (40 * i) % (2 * span)
    return x if x <= span else 2 * span - x


def _write_clip(assets: Path, name: str, *, fps: int, seconds: float, codec: str = "h264",
                size=(640, 360), square=True) -> str:
    width, height = size
    with av.open(str(assets / TENANT / name), "w", format="mp4") as container:
        stream = container.add_stream(codec, rate=fps)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.time_base = Fraction(1, fps)
        for i in range(round(fps * seconds)):
            rgb = np.zeros((height, width, 3), dtype=np.uint8)
            if square:
                x = _square_x(i, width)
                rgb[100:100 + SQUARE, x:x + SQUARE] = 255
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = i
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return name


@pytest.fixture
def square_clip(assets):
    return _write_clip(assets, "square30", fps=30, seconds=4)


@pytest.fixture
def square_clip_60fps(assets):
    return _write_clip(assets, "square60", fps=60, seconds=4)


@pytest.fixture
def square_clip_25fps(assets):
    return _write_clip(assets, "square25", fps=25, seconds=4)


@pytest.fixture
def black_clip(assets):
    return _write_clip(assets, "black", fps=30, seconds=4, square=False)


@pytest.fixture
def long_clip(assets):
    return _write_clip(assets, "long", fps=1, seconds=130, size=(64, 64), square=False)


@pytest.fixture
def mpeg2_clip(assets):
    return _write_clip(assets, "mpeg2", fps=30, seconds=1, codec="mpeg2video")


def _analyze(client, asset, **body):
    return client.post(f"/videos/{asset}/analyze", params={"tenant_id": TENANT}, json=body)


def _track(client, asset):
    response = _analyze(client, asset, mode="track", sample_fps=30)
    assert response.status_code == 200, response.text
    return response.json()


def test_fast_moving_square_keeps_one_track_id_at_30_fps(client, square_clip):
    body = _track(client, square_clip)
    ids = {d["track_id"] for f in body["frames"] for d in f["detections"]}
    assert ids == {1}
    # Held on every frame after ByteTrack confirms it (2 frames); at 2 fps it never holds.
    assert len(body["frames"]) >= 118


def test_30_fps_source_analyses_every_frame(client, square_clip):
    body = _track(client, square_clip)
    assert body["video"]["sampled_frames"] == 120
    assert body["video"]["effective_fps"] == 30.0
    assert body["video"]["width"] == 640 and body["video"]["height"] == 360
    assert body["video"]["duration_s"] == pytest.approx(4.0, abs=0.1)


def test_60_fps_source_is_sampled_down_to_30(client, square_clip_60fps):
    body = _track(client, square_clip_60fps)
    assert body["video"]["effective_fps"] == 30.0
    assert body["video"]["sampled_frames"] == 120
    # Every other native frame: sampled frame N is native frame 2N, at N / 30 s.
    assert all(f["ts"] == pytest.approx(f["index"] / 30, abs=1e-3) for f in body["frames"])


def test_40_fps_source_is_analysed_at_30_not_above(client, assets):
    # The plan caps analysis at 30 fps; one native frame in four is dropped.
    body = _track(client, _write_clip(assets, "square40", fps=40, seconds=4))
    assert body["video"]["effective_fps"] == 30.0
    assert body["video"]["sampled_frames"] == 30 * 4


def _write_vfr_clip(assets: Path, name: str) -> list[float]:
    """2 s at 30 fps, 3 s at 10 fps (a phone dropping frames), 2 s at 30 fps; the
    square moves 40 px a frame. Returns each frame's time in seconds."""
    times = [i / 30 for i in range(60)] + [2 + i / 10 for i in range(30)] + [5 + i / 30 for i in range(60)]
    with av.open(str(assets / TENANT / name), "w", format="mp4") as container:
        stream = container.add_stream("h264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 640, 360, "yuv420p"
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)
        for i, t in enumerate(times):
            rgb = np.zeros((360, 640, 3), dtype=np.uint8)
            x = _square_x(i, 640)
            rgb[100:100 + SQUARE, x:x + SQUARE] = 255
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = round(t * 1000)
            frame.time_base = Fraction(1, 1000)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return times


def test_variable_frame_rate_clip_analyses_every_native_frame_once(client, assets):
    # Every stretch is at or below 30 fps, so every native frame is analysed once,
    # at its own timestamp, and the frame endpoint returns that same picture.
    times = _write_vfr_clip(assets, "vfr")
    body = _track(client, "vfr")
    assert body["video"]["sampled_frames"] == len(times) == 150
    for frame in body["frames"]:
        index = frame["index"]
        assert frame["ts"] == pytest.approx(times[index], abs=2e-3)
        assert frame["detections"][0]["box"]["x"] == pytest.approx(_square_x(index, 640), abs=3)
    for index in (0, 59, 60, 75, 89, 90, 149):
        image = Image.open(io.BytesIO(_frame(client, "vfr", index).content))
        xs = np.nonzero(np.asarray(image.convert("L"))[100 + SQUARE // 2] > 128)[0]
        assert xs.min() == pytest.approx(_square_x(index, 640), abs=3), index


def test_25_fps_source_uses_every_native_frame(client, square_clip_25fps):
    body = _track(client, square_clip_25fps)
    assert body["video"]["effective_fps"] == 25.0
    assert body["video"]["sampled_frames"] == 100


def test_frames_without_detections_are_omitted(client, black_clip):
    assert _track(client, black_clip)["frames"] == []


def test_track_response_matches_the_contract(client, square_clip):
    body = _track(client, square_clip)
    assert body["status"] == "completed"
    frame = body["frames"][0]
    assert frame["ts"] == pytest.approx(frame["index"] / 30.0, abs=1e-3)
    detection = frame["detections"][0]
    assert detection["label"] == "person"
    assert set(detection["box"]) == {"x", "y", "width", "height"}
    # The square is 120 px and the clip is not resized (long side already 640).
    assert detection["box"]["width"] == pytest.approx(SQUARE, abs=4)
    assert body["provenance"]["model_id"] == "yolox-s"
    assert {"model_version", "duration_ms", "gpu_uuid"} <= set(body["provenance"])
    assert "keyframes" not in body


def test_boxes_are_in_source_pixels_when_frames_are_downscaled(client, assets):
    asset = _write_clip(assets, "hd", fps=30, seconds=1, size=(1280, 720))
    body = _track(client, asset)
    box = body["frames"][0]["detections"][0]["box"]
    assert box["width"] == pytest.approx(SQUARE, abs=6)
    assert box["y"] == pytest.approx(100, abs=6)


def test_detector_sees_frames_with_a_640_px_long_side(client, service, assets, monkeypatch):
    sizes = []

    def spy(images, conf):
        sizes.extend(image.size for image in images)
        return _fake_detect_batch(images, conf)

    monkeypatch.setattr(service, "detect_batch", spy)
    _track(client, _write_clip(assets, "hd", fps=30, seconds=1, size=(1280, 720)))
    assert set(sizes) == {(640, 360)}


def test_detector_runs_in_batches_of_8(client, service, square_clip, monkeypatch):
    batches = []

    def spy(images, conf):
        batches.append(len(images))
        return _fake_detect_batch(images, conf)

    monkeypatch.setattr(service, "detect_batch", spy)
    _track(client, square_clip)
    assert batches == [8] * 15


def test_max_frames_caps_the_sampled_frames(client, square_clip):
    body = _analyze(client, square_clip, mode="track", max_frames=10).json()
    assert body["video"]["sampled_frames"] == 10
    assert max(f["index"] for f in body["frames"]) <= 9


@pytest.mark.parametrize("body", [{"max_frames": 3601}, {"sample_fps": 31}, {"sample_fps": 0},
                                  {"model": "rtdetr-r50vd"}, {"mode": "segment"}, {"conf": 1.5}])
def test_rejects_out_of_bounds_requests(client, square_clip, body):
    assert _analyze(client, square_clip, **{"mode": "track", **body}).status_code == 422


def test_rejects_video_over_120_seconds(client, long_clip):
    response = _analyze(client, long_clip, mode="track")
    assert response.status_code == 413
    assert response.json()["code"] == "VIDEO_TOO_LONG"


def test_rejects_unsupported_codec(client, mpeg2_clip):
    response = _analyze(client, mpeg2_clip, mode="track")
    assert response.status_code == 415
    assert response.json()["code"] == "UNSUPPORTED_CODEC"


def test_rejects_a_file_that_is_not_a_video(client, assets):
    (assets / TENANT / "notes").write_bytes(b"not a video at all")
    response = _analyze(client, "notes", mode="track")
    assert response.status_code == 422
    assert response.json()["code"] == "UNDECODABLE_VIDEO"


def test_unknown_asset_is_404(client):
    assert _analyze(client, "missing", mode="track").status_code == 404


def test_another_tenants_asset_is_404(client, square_clip):
    response = client.post(f"/videos/{square_clip}/analyze", params={"tenant_id": "tenant-b"},
                           json={"mode": "track"})
    assert response.status_code == 404


@pytest.mark.parametrize("tenant,asset", [("tenant-a", ".."), ("..", "tenant-a"), ("tenant-a", "..%2Fx")])
def test_paths_cannot_escape_the_assets_root(client, tenant, asset):
    response = client.post(f"/videos/{asset}/analyze", params={"tenant_id": tenant}, json={"mode": "track"})
    assert response.status_code in (400, 404)


def test_keyframes_mode_returns_first_frame(client, square_clip):
    body = _analyze(client, square_clip, mode="keyframes").json()
    assert body["keyframes"][0]["index"] == 0
    assert "frames" not in body


def test_keyframes_keep_at_most_8_highest_change_first(client, assets):
    # A white/black flip every 15 frames: every flip is a full-frame change.
    path = assets / TENANT / "flips"
    with av.open(str(path), "w", format="mp4") as container:
        stream = container.add_stream("h264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
        for i in range(30 * 10):
            value = 255 if (i // 15) % 2 else 0
            frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), value, dtype=np.uint8), format="rgb24")
            frame.pts = i
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    keyframes = _analyze(client, "flips", mode="keyframes").json()["keyframes"]
    assert len(keyframes) == 8
    assert keyframes[0]["index"] == 0
    scores = [k["change_score"] for k in keyframes]
    assert scores == sorted(scores, reverse=True)
    assert all(k["change_score"] >= 0.15 for k in keyframes)
    assert all(k["ts"] == pytest.approx(k["index"] / 30.0, abs=1e-3) for k in keyframes)


def test_static_clip_has_only_the_first_keyframe(client, black_clip):
    keyframes = _analyze(client, black_clip, mode="keyframes").json()["keyframes"]
    assert [k["index"] for k in keyframes] == [0]


def _frame(client, asset, index, tenant=TENANT):
    return client.get(f"/videos/{asset}/frames/{index}", params={"tenant_id": tenant})


def test_frame_endpoint_returns_png(client, square_clip):
    _analyze(client, square_clip, mode="track")
    assert _frame(client, square_clip, 0).headers["content-type"] == "image/png"


def test_frame_endpoint_returns_the_sampled_frame_at_source_resolution(client, square_clip_60fps):
    _analyze(client, square_clip_60fps, mode="track", sample_fps=30)
    # Sampled frame 10 at 30 fps is native frame 20 of the 60 fps clip.
    image = Image.open(io.BytesIO(_frame(client, square_clip_60fps, 10).content))
    assert image.size == (640, 360)
    xs = np.nonzero(np.asarray(image.convert("L"))[100 + SQUARE // 2] > 128)[0]
    assert xs.min() == pytest.approx(_square_x(20, 640), abs=3)


def test_frame_endpoint_404s_before_analyze_and_past_the_end(client, square_clip):
    assert _frame(client, square_clip, 0).status_code == 404
    _analyze(client, square_clip, mode="track")
    assert _frame(client, square_clip, 120).status_code == 404
    assert _frame(client, square_clip, -1).status_code in (404, 422)


def test_frame_endpoint_404s_for_another_tenant(client, square_clip):
    _analyze(client, square_clip, mode="track")
    assert _frame(client, square_clip, 0, tenant="tenant-b").status_code == 404


def test_backend_key_is_required(client, square_clip, monkeypatch):
    monkeypatch.setenv("BACKEND_API_KEY", KEY)
    assert _analyze(client, square_clip, mode="track").status_code == 401
    assert _frame(client, square_clip, 0).status_code == 401
    assert client.get("/health").status_code == 200
    ok = client.post(f"/videos/{square_clip}/analyze", params={"tenant_id": TENANT},
                     json={"mode": "track"}, headers={"Authorization": f"Bearer {KEY}"})
    assert ok.status_code == 200


def _install_fake_yolox(monkeypatch, batches):
    """torch and yolox stand-ins, so the real vision-yolox runner loads without a GPU.
    The fake model's postprocess returns one person box (YOLOX rows) per image."""
    import contextlib

    class Tensor:
        def __init__(self, array):
            self.array = array

        def to(self, device):
            return self

    class Model:
        def load_state_dict(self, state):
            pass

        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, batch):
            batches.append(len(batch.array))
            return batch

    class Rows(list):
        def tolist(self):
            return list(self)

    def postprocess(raw, num_classes, conf_thre, nms_thre):
        # x0, y0, x1, y1, obj_conf, class_conf, class_idx (0 = person), in letterbox pixels
        return [Rows([[10.0, 20.0, 110.0, 220.0, 0.95, 0.95, 0]]) for _ in raw.array]

    torch = SimpleNamespace(
        from_numpy=Tensor,
        inference_mode=contextlib.nullcontext,
        cuda=SimpleNamespace(is_available=lambda: False),
        hub=SimpleNamespace(load_state_dict_from_url=lambda url, map_location=None: {"model": {}}),
    )
    yolox_exp = SimpleNamespace(get_exp=lambda exp_name: SimpleNamespace(get_model=Model))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "yolox", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "yolox.exp", yolox_exp)
    monkeypatch.setitem(sys.modules, "yolox.utils", SimpleNamespace(postprocess=postprocess))


def test_track_runs_through_the_real_yolox_runner(service, assets, monkeypatch, square_clip, request):
    # The other tests replace detect_batch; this one loads services/vision-yolox/main.py
    # the way the deployed service does. On gpu003 that load failed with
    # "PydanticUndefinedAnnotation: name 'Detection' is not defined" and every track call was a 500.
    batches = []
    _install_fake_yolox(monkeypatch, batches)
    request.addfinalizer(lambda: sys.modules.pop("vision_yolox_runner", None))
    monkeypatch.setattr(service, "ASSETS_ROOT", assets)
    monkeypatch.delenv("BACKEND_API_KEY", raising=False)

    response = _analyze(TestClient(service.app), square_clip, mode="track")

    assert response.status_code == 200, response.text
    assert batches == [8] * 15
    detections = [d for f in response.json()["frames"] for d in f["detections"]]
    assert detections and {d["label"] for d in detections} == {"person"}
