import base64
import hashlib
import hmac
import json
import secrets
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


REPO_ROOT = Path(__file__).resolve().parents[2]
GATEWAY_DIR = REPO_ROOT / "model-gateway"
SERVICES_DIR = REPO_ROOT / "services"
SIGNING_KEY = secrets.token_hex(32)


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode()


def _token(key: str = SIGNING_KEY, **overrides) -> str:
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "iss": "sw4e-control-plane",
        "aud": "model-gateway",
        "exp": int(time.time()) + 300,
        "userId": "control-plane",
        "tenantId": "control-plane",
        "permittedTasks": ["image", "audio"],
        "permittedModelIds": [],
    }
    payload.update(overrides)
    signing_input = f"{_b64(json.dumps(header).encode())}.{_b64(json.dumps(payload).encode())}"
    signature = hmac.new(key.encode(), signing_input.encode(), hashlib.sha256).digest()
    return f"{signing_input}.{_b64(signature)}"


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


VALID = lambda: _auth(_token())  # noqa: E731
WRONG_KEY = lambda: _auth(_token(key=secrets.token_hex(32)))  # noqa: E731
EXPIRED = lambda: _auth(_token(exp=int(time.time()) - 60))  # noqa: E731


@pytest.fixture
def outputs(tmp_path):
    root = tmp_path / "outputs"
    (root / "images").mkdir(parents=True)
    (root / "images" / "result.png").write_bytes(b"png bytes")
    (tmp_path / "outside.txt").write_text("not for you")
    return root


@pytest.fixture
def client(outputs, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_GATEWAY_JWT_SECRET", SIGNING_KEY)
    monkeypatch.setenv("OUTPUT_ROOT", str(outputs))
    monkeypatch.setenv("GATEWAY_ASSETS_ROOT", str(tmp_path / "assets"))
    monkeypatch.syspath_prepend(str(GATEWAY_DIR))
    monkeypatch.syspath_prepend(str(SERVICES_DIR))
    monkeypatch.setenv("MODEL_REGISTRY_PATH", str(GATEWAY_DIR / "registry.yaml"))
    for name in ("main", "assets", "auth", "tenant_store"):
        sys.modules.pop(name, None)
    import main as gateway_main

    return TestClient(gateway_main.app)


def _upload(client, headers=None):
    return client.post(
        "/uploads/audio",
        files={"file": ("ref.wav", b"RIFF fake wav", "audio/wav")},
        headers=headers or {},
    )


def _stored_uploads(outputs: Path) -> list[Path]:
    uploads = outputs / "uploads"
    return list(uploads.iterdir()) if uploads.exists() else []


def test_read_without_key_is_refused(client):
    assert client.get("/outputs/images/result.png").status_code == 401


def test_read_of_missing_file_without_key_looks_the_same(client):
    assert client.get("/outputs/images/missing.png").status_code == 401


def test_read_with_wrong_key_is_refused(client):
    assert client.get("/outputs/images/result.png", headers=WRONG_KEY()).status_code == 401


def test_read_with_expired_key_is_refused(client):
    assert client.get("/outputs/images/result.png", headers=EXPIRED()).status_code == 401


def test_read_with_valid_key_returns_the_file(client):
    response = client.get("/outputs/images/result.png", headers=VALID())

    assert (response.status_code, response.content) == (200, b"png bytes")


def test_missing_file_with_valid_key_is_not_found(client):
    assert client.get("/outputs/images/missing.png", headers=VALID()).status_code == 404


def test_dot_dot_escape_is_refused(client):
    assert client.get("/outputs/%2e%2e/outside.txt", headers=VALID()).status_code == 404


def test_encoded_slash_escape_is_refused(client):
    assert client.get("/outputs/images/..%2F..%2Foutside.txt", headers=VALID()).status_code == 404


def test_symlink_out_of_the_root_is_refused(client, outputs, tmp_path):
    (outputs / "link.txt").symlink_to(tmp_path / "outside.txt")

    assert client.get("/outputs/link.txt", headers=VALID()).status_code == 404


def test_upload_without_key_is_refused_and_stores_nothing(client, outputs):
    response = _upload(client)

    assert (response.status_code, _stored_uploads(outputs)) == (401, [])


def test_upload_with_wrong_key_is_refused_and_stores_nothing(client, outputs):
    response = _upload(client, WRONG_KEY())

    assert (response.status_code, _stored_uploads(outputs)) == (401, [])


def test_upload_with_expired_key_is_refused_and_stores_nothing(client, outputs):
    response = _upload(client, EXPIRED())

    assert (response.status_code, _stored_uploads(outputs)) == (401, [])


def test_valid_upload_is_readable_with_the_key(client):
    stored_url = _upload(client, VALID()).json()["url"]
    path = "/outputs/" + stored_url.split("/outputs/", 1)[1]

    assert client.get(path, headers=VALID()).content == b"RIFF fake wav"
