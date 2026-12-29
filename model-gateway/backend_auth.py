"""The key the gateway presents to its backends (services/vision-common/vision_backend_auth.py
checks it; vLLM checks it as VLLM_API_KEY). Unset BACKEND_API_KEY sends nothing,
so deployments without a key (gpu004) are unchanged."""

from __future__ import annotations

import os


def backend_headers() -> dict[str, str]:
    key = os.environ.get("BACKEND_API_KEY", "")
    return {"Authorization": f"Bearer {key}"} if key else {}
