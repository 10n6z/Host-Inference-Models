"""Gateway proxy for vision-video: JWT task video-analysis, tenant from the token, uniform 404."""
import base64
import hashlib
import hmac
import json
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
GATEWAY_DIR = REPO_ROOT / "model-gateway"
SERVICES_DIR = REPO_ROOT / "services"
SIGNING_KEY = "gateway-video-routes-test-key-with-sufficient-length"
BACKEND_KEY = "backend-test-key"
ANALYZE_BODY = {"mode": "track", "sample_fps": 30, "max_frames": 3600, "model": "yolox-s", "conf": 0.3}


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode()


def _token(**overrides) -> str:
    payload = {
        "iss": "sw4e-control-plane",
        "aud": "model-gateway",
        "exp": int(time.time()) + 300,
        "userId": "user-1",
        "tenantId": "tenant-a",
        "permittedTasks": ["video-analysis"],
        "permittedModelIds": ["yolox-s"],
        **overrides,
    }
    signing_input = f"{_b64(json.dumps({'alg': 'HS256', 'typ': 'JWT'}).encode())}.{_b64(json.dumps(payload).encode())}"
    signature = hmac.new(SIGNING_KEY.encode(), signing_input.encode(), hashlib.sha256).digest()
    return f"{signing_input}.{_b64(signature)}"


def _auth(**overrides) -> dict:
    return {"Authorization": f"Bearer {_token(**overrides)}"}


@pytest.fixture
def gateway(monkeypatch):
    monkeypatch.setenv("MODEL_GATEWAY_JWT_SECRET", SIGNING_KEY)
    monkeypatch.setenv("MODEL_REGISTRY_PATH", str(GATEWAY_DIR / "registry.yaml"))
    monkeypatch.setenv("BACKEND_API_KEY", BACKEND_KEY)
    monkeypatch.syspath_prepend(str(GATEWAY_DIR))
    monkeypatch.syspath_prepend(str(SERVICES_DIR))
    for name in ("main", "assets", "auth", "tenant_store"):
        sys.modules.pop(name, None)
    import main

    return main


@pytest.fixture
def upstream():
    """The vision-video backend: set .reply to (status, json body | png bytes)."""
    holder = MagicMock()
    holder.reply = (200, {})

    def respond(*_, **__):
        status, body = holder.reply
        response = MagicMock(status_code=status)
        if isinstance(body, bytes):
            response.content = body
            response.headers = {"content-type": "image/png"}
        else:
            response.json = lambda: body
            response.content = json.dumps(body).encode()
            response.headers = {"content-type": "application/json"}
        return response

    with patch("main.httpx.AsyncClient") as client_cls:
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.post.side_effect = respond
        client.get.side_effect = respond
        client_cls.return_value = client
        holder.client = client
        yield holder


def test_analyze_requires_a_token(gateway, upstream):
    response = TestClient(gateway.app).post("/videos/asset-1/analyze", json=ANALYZE_BODY)
    assert response.status_code == 401
    upstream.client.post.assert_not_called()


def test_analyze_without_video_analysis_task_is_403(gateway, upstream):
    response = TestClient(gateway.app).post(
        "/videos/asset-1/analyze", json=ANALYZE_BODY,
        headers=_auth(permittedTasks=["object-detection"]),
    )
    assert response.status_code == 403
    assert response.json()["code"] == "GATEWAY_SCOPE_DENIED"
    upstream.client.post.assert_not_called()


def test_analyze_without_the_model_is_403(gateway, upstream):
    response = TestClient(gateway.app).post(
        "/videos/asset-1/analyze", json=ANALYZE_BODY, headers=_auth(permittedModelIds=["rtdetr-r50vd"]),
    )
    assert response.status_code == 403


def test_frames_without_video_analysis_task_is_403(gateway, upstream):
    response = TestClient(gateway.app).get(
        "/videos/asset-1/frames/0", headers=_auth(permittedTasks=["object-detection"]),
    )
    assert response.status_code == 403
    upstream.client.get.assert_not_called()


def test_analyze_forwards_to_vision_video_with_the_tokens_tenant_and_backend_key(gateway, upstream):
    reply = {"status": "completed", "video": {"effective_fps": 30.0}, "frames": [], "provenance": {}}
    upstream.reply = (200, reply)
    response = TestClient(gateway.app).post("/videos/asset-1/analyze", json=ANALYZE_BODY, headers=_auth())

    assert response.status_code == 200
    assert response.json() == reply
    call = upstream.client.post.await_args
    # The registry's vision-video service (compose hostname; the host renderer rewrites it).
    assert call.args[0] == "http://vision-video:8128/videos/asset-1/analyze"
    assert call.kwargs["params"] == {"tenant_id": "tenant-a"}
    assert call.kwargs["json"] == ANALYZE_BODY
    assert call.kwargs["headers"]["Authorization"] == f"Bearer {BACKEND_KEY}"


def test_analyze_ignores_a_tenant_in_the_request(gateway, upstream):
    upstream.reply = (200, {"status": "completed"})
    TestClient(gateway.app).post(
        "/videos/asset-1/analyze", params={"tenant_id": "tenant-b"},
        json={**ANALYZE_BODY, "tenant_id": "tenant-b"}, headers=_auth(),
    )
    call = upstream.client.post.await_args
    assert call.kwargs["params"] == {"tenant_id": "tenant-a"}
    assert "tenant_id" not in call.kwargs["json"]


def test_another_tenants_asset_is_a_uniform_404(gateway, upstream):
    # vision-video only looks in the caller's tenant directory, so another tenant's
    # asset is "not found" there; the gateway's 404 says nothing more.
    upstream.reply = (404, {"code": "ASSET_NOT_FOUND", "message": "Asset not found"})
    client = TestClient(gateway.app)
    other = client.post("/videos/asset-of-tenant-a/analyze", json=ANALYZE_BODY, headers=_auth(tenantId="tenant-b"))
    missing = client.post("/videos/no-such-asset/analyze", json=ANALYZE_BODY, headers=_auth(tenantId="tenant-b"))

    assert other.status_code == missing.status_code == 404
    assert upstream.client.post.await_args.kwargs["params"] == {"tenant_id": "tenant-b"}
    strip = lambda body: {**body, "metadata": None, "error": {**body["error"], "message": None}}  # noqa: E731
    assert strip(other.json()) == strip(missing.json())
    assert other.json()["error"]["type"] == "UnknownAsset"


@pytest.mark.parametrize("asset", ["..", "a.b", "a%3Fb", "a%23b"])
def test_odd_asset_ids_are_404_without_a_backend_call(gateway, upstream, asset):
    response = TestClient(gateway.app).post(f"/videos/{asset}/analyze", json=ANALYZE_BODY, headers=_auth())
    assert response.status_code == 404
    upstream.client.post.assert_not_called()


@pytest.mark.parametrize(
    "status,code", [(413, "VIDEO_TOO_LONG"), (415, "UNSUPPORTED_CODEC"), (422, "UNDECODABLE_VIDEO")]
)
def test_video_errors_keep_their_status_and_code(gateway, upstream, status, code):
    upstream.reply = (status, {"code": code, "message": "nope"})
    response = TestClient(gateway.app).post("/videos/asset-1/analyze", json=ANALYZE_BODY, headers=_auth())
    assert response.status_code == status
    assert response.json()["error"]["type"] == code
    assert response.json()["status"] == "failed"


def test_frame_streams_png_from_vision_video(gateway, upstream):
    upstream.reply = (200, b"\x89PNG\r\n\x1a\nframe")
    response = TestClient(gateway.app).get("/videos/asset-1/frames/7", headers=_auth())

    assert response.status_code == 200
    assert response.content == b"\x89PNG\r\n\x1a\nframe"
    assert response.headers["content-type"] == "image/png"
    call = upstream.client.get.await_args
    assert call.args[0] == "http://vision-video:8128/videos/asset-1/frames/7"
    assert call.kwargs["params"] == {"tenant_id": "tenant-a"}
    assert call.kwargs["headers"]["Authorization"] == f"Bearer {BACKEND_KEY}"


def test_frame_of_another_tenants_asset_is_404(gateway, upstream):
    upstream.reply = (404, {"code": "ASSET_NOT_FOUND", "message": "Asset not found"})
    response = TestClient(gateway.app).get("/videos/asset-1/frames/0", headers=_auth(tenantId="tenant-b"))
    assert response.status_code == 404
    assert response.json()["error"]["type"] == "UnknownAsset"


def test_unreachable_vision_video_is_503(gateway):
    import httpx

    with patch("main.httpx.AsyncClient") as client_cls:
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.post.side_effect = httpx.ConnectError("refused")
        client_cls.return_value = client
        response = TestClient(gateway.app).post("/videos/asset-1/analyze", json=ANALYZE_BODY, headers=_auth())
    assert response.status_code == 503
