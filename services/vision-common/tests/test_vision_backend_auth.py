import sys
from pathlib import Path

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vision_backend_auth import require_backend_key

KEY = "backend-test-key"


@pytest.fixture
def client():
    app = FastAPI(dependencies=[Depends(require_backend_key)])
    app.get("/health")(lambda: {"status": "ok"})
    app.get("/metrics")(lambda: "metrics")
    app.post("/generate/detect/yolox")(lambda: {"detections": []})
    return TestClient(app)


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer wrong"}, {"Authorization": KEY}, {"Authorization": f"Bearer {KEY}x"}],
)
def test_rejects_missing_or_wrong_key(client, monkeypatch, headers):
    monkeypatch.setenv("BACKEND_API_KEY", KEY)
    assert client.post("/generate/detect/yolox", headers=headers).status_code == 401


def test_accepts_the_right_key(client, monkeypatch):
    monkeypatch.setenv("BACKEND_API_KEY", KEY)
    response = client.post("/generate/detect/yolox", headers={"Authorization": f"Bearer {KEY}"})
    assert response.status_code == 200


def test_only_health_stays_open(client, monkeypatch):
    monkeypatch.setenv("BACKEND_API_KEY", KEY)
    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 401


def test_no_key_configured_leaves_backend_open(client, monkeypatch):
    # gpu004's compose deployment sets no key and must keep working.
    monkeypatch.delenv("BACKEND_API_KEY", raising=False)
    assert client.post("/generate/detect/yolox").status_code == 200
