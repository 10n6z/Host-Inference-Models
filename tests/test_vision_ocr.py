import base64
import io
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
SERVICE_DIR = REPO_ROOT / "services" / "vision-ocr"


class _FakePaddleOCR:
    """Stands in for PaddleOCR: slow to build and not reentrant, like Paddle predictors."""

    instances = 0

    def __init__(self, **_kwargs):
        time.sleep(0.05)
        type(self).instances += 1
        self._busy = threading.Lock()
        self.overlaps = 0

    def ocr(self, _arr, cls=True):
        if not self._busy.acquire(blocking=False):
            self.overlaps += 1
            return [[]]
        try:
            time.sleep(0.02)
            return [[[[[0, 0], [10, 0], [10, 10], [0, 10]], ("line", 0.9)]]]
        finally:
            self._busy.release()


@pytest.fixture
def service_module(monkeypatch):
    monkeypatch.syspath_prepend(str(SERVICE_DIR))
    monkeypatch.syspath_prepend(str(REPO_ROOT / "services" / "vision-common"))
    _FakePaddleOCR.instances = 0
    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCR=_FakePaddleOCR))
    if "main" in sys.modules:
        del sys.modules["main"]
    import main

    return main


def _png_b64():
    buffer = io.BytesIO()
    Image.new("RGB", (40, 20), color="white").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def test_concurrent_requests_share_one_engine_without_overlapping(service_module):
    request = service_module.OcrRequest(image=_png_b64(), language="en")
    barrier = threading.Barrier(12)

    def call():
        barrier.wait()
        return service_module.ocr(request)

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(lambda _: call(), range(12)))

    engine = service_module._ocr_pool["en"]
    assert _FakePaddleOCR.instances == 1
    assert engine.overlaps == 0
    assert all([w.text for w in r.words] == ["line"] for r in results)
