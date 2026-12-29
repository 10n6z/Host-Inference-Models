"""The gateway presents BACKEND_API_KEY to every backend it calls, and nothing when unset."""
import base64
import hashlib
import hmac
import json
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
GATEWAY_DIR = REPO_ROOT / "model-gateway"
SERVICES_DIR = REPO_ROOT / "services"
SIGNING_KEY = "gateway-backend-headers-test-key-with-sufficient-length"
BACKEND_KEY = "backend-test-key"

# (gateway request, upstream reply) per backend call path: plain service, vLLM, rasterizer.
CALLS = {
    "vision-service": (
        ("/generate", {"model": "yolox-s", "input": {"image": "aGk="}}),
        {"detections": []},
    ),
    "vllm": (
        ("/generate", {"model": "vision-planner", "input": {"prompt": "hi"}}),
        {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]},
    ),
    "document-rasterizer": (
        ("/documents/asset-1/rasterize", {"mime_type": "application/pdf"}),
        {"status": "completed", "pages": []},
    ),
}


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode()


def _client(gateway) -> TestClient:
    models = gateway._models_payload()
    payload = {
        "iss": "sw4e-control-plane",
        "aud": "model-gateway",
        "exp": int(time.time()) + 300,
        "userId": "user-1",
        "tenantId": "tenant-a",
        "permittedTasks": sorted({m["task"] for m in models}),
        "permittedModelIds": sorted({m["id"] for m in models}),
    }
    signing_input = f"{_b64(json.dumps({'alg': 'HS256', 'typ': 'JWT'}).encode())}.{_b64(json.dumps(payload).encode())}"
    signature = hmac.new(SIGNING_KEY.encode(), signing_input.encode(), hashlib.sha256).digest()
    return TestClient(gateway.app, headers={"Authorization": f"Bearer {signing_input}.{_b64(signature)}"})


def _upstream_headers(monkeypatch, call: str) -> dict:
    monkeypatch.setenv("MODEL_GATEWAY_JWT_SECRET", SIGNING_KEY)
    monkeypatch.setenv("MODEL_REGISTRY_PATH", str(GATEWAY_DIR / "registry.yaml"))
    monkeypatch.syspath_prepend(str(GATEWAY_DIR))
    monkeypatch.syspath_prepend(str(SERVICES_DIR))
    for name in ("main", "assets", "auth", "tenant_store"):
        sys.modules.pop(name, None)
    import main as gateway

    (path, body), reply = CALLS[call]
    upstream = AsyncMock(status_code=200)
    upstream.json = lambda: reply
    # main and adapters.vllm share the one httpx module, so this catches both.
    with patch("main.httpx.AsyncClient") as client_cls:
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.post.return_value = upstream
        client_cls.return_value = client
        response = _client(gateway).post(path, json=body)
    assert response.status_code == 200, response.text
    return client.post.await_args.kwargs["headers"]


@pytest.mark.parametrize("call", CALLS)
def test_sends_backend_key(monkeypatch, call):
    monkeypatch.setenv("BACKEND_API_KEY", BACKEND_KEY)
    assert _upstream_headers(monkeypatch, call)["Authorization"] == f"Bearer {BACKEND_KEY}"


@pytest.mark.parametrize("call", CALLS)
def test_sends_no_authorization_without_a_key(monkeypatch, call):
    # The caller's gateway JWT must never leak to a backend either.
    monkeypatch.delenv("BACKEND_API_KEY", raising=False)
    assert "Authorization" not in _upstream_headers(monkeypatch, call)
