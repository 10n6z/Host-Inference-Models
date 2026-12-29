"""Shared-secret check for the vision backends: only the gateway may call them.

Mount on the app (``FastAPI(..., dependencies=[Depends(require_backend_key)])``).
When BACKEND_API_KEY is set, every route but /health and /metrics needs
``Authorization: Bearer <BACKEND_API_KEY>``, the header the gateway sends and the
one vLLM's own key check (VLLM_API_KEY) reads. Unset, the check is off: the
gpu004 compose deployment does not configure a key and keeps working unchanged.
"""

from __future__ import annotations

import hmac
import os

from fastapi import HTTPException, Request

# Liveness and Prometheus scrapes stay open, as vLLM leaves them.
OPEN_PATHS = frozenset({"/health", "/metrics"})


def require_backend_key(request: Request) -> None:
    key = os.environ.get("BACKEND_API_KEY", "")
    if not key or request.url.path in OPEN_PATHS:
        return
    supplied = request.headers.get("authorization", "")
    if not hmac.compare_digest(supplied.encode(), f"Bearer {key}".encode()):
        raise HTTPException(status_code=401, detail="backend key missing or wrong")
