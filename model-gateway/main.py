from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import httpx
import yaml
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

import metrics as gateway_metrics

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVICES_ROOT = REPO_ROOT / "services"
if str(SERVICES_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICES_ROOT))

from common.responses import build_failed_response, build_success_response, utc_now_iso
from adapters import ollama, vllm
from backend_auth import backend_headers
from auth import GatewayAuthError, GatewayClaims, require_gateway_scope, require_model_scope
from assets import ASSETS_ROOT, MAX_ASSET_BYTES, AssetTooLargeError, save_tenant_asset
from tenant_store import (
    TenantGatewayJob,
    get_asset as get_tenant_asset,
    get_job as get_tenant_job,
    record_job as record_tenant_job,
)

load_dotenv(REPO_ROOT / "servers" / ".env")
load_dotenv(REPO_ROOT / ".env")

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

REGISTRY_PATH = Path(os.getenv("MODEL_REGISTRY_PATH", Path(__file__).parent / "registry.yaml"))
GATEWAY_TIMEOUT_SECONDS = float(os.getenv("GATEWAY_TIMEOUT_SECONDS", "300"))
GATEWAY_PUBLIC_BASE_URL = os.getenv("GATEWAY_PUBLIC_BASE_URL", "http://localhost:9000").rstrip("/")

app = FastAPI(title="Model Server Gateway")
gateway_jobs: dict[str, dict[str, Any]] = {}


@app.exception_handler(GatewayAuthError)
async def gateway_auth_error_handler(_: Request, exc: GatewayAuthError):
    return JSONResponse(status_code=exc.status_code, content={"code": exc.code})

# Serve generated assets so clients only need to reach the gateway, not the
# per-model containers (their public URLs use internal compose hostnames).
OUTPUT_ROOT = Path(os.getenv("OUTPUT_ROOT", "/outputs"))


@app.get("/outputs/{file_path:path}")
def get_output(file_path: str, claims: GatewayClaims = Depends(require_gateway_scope)):
    # The key is checked before any lookup, so outsiders can't tell a missing
    # file from an existing one. resolve() also follows symlinks out of the root.
    root = OUTPUT_ROOT.resolve()
    target = (root / file_path).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        return JSONResponse(status_code=404, content={"code": "OUTPUT_NOT_FOUND"})
    return FileResponse(target)

def _load_registry() -> dict[str, Any]:
    with open(REGISTRY_PATH, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _registry_models() -> dict[str, dict[str, Any]]:
    registry = _load_registry()
    return registry.get("models") or {}


def _registry_services() -> dict[str, dict[str, Any]]:
    registry = _load_registry()
    return registry.get("services") or {}


def _models_payload() -> list[dict[str, Any]]:
    models = []
    for model_id, entry in sorted(_registry_models().items()):
        models.append(
            {
                "id": model_id,
                "displayName": entry.get("display_name", model_id),
                "modality": entry.get("modality", "text-to-speech"),
                "task": entry.get("task", entry.get("modality", "text-to-speech")),
                "mode": entry.get("mode", "sync"),
                "service": entry.get("service"),
                "family": entry.get("family"),
                "endpoint": entry.get("endpoint"),
                "fields": entry.get("fields") or {},
                "license": entry.get("license"),
                "commercial_use": ("yes" if entry.get("commercial_use") is True else "no" if entry.get("commercial_use") is False else entry.get("commercial_use")),
                "implemented": entry.get("implemented", True),
                "source_repo": entry.get("source_repo"),
            }
        )
    return models


def _map_http_status_to_error_type(status_code: int, upstream_body: dict[str, Any]) -> str:
    if status_code == 422:
        return "ValidationError"
    if status_code in (503, 504):
        return "ServiceUnavailable"
    upstream_code = str(upstream_body.get("code", "")).upper()
    if "MODEL" in upstream_code and "LOAD" in upstream_code:
        return "ModelLoadError"
    if status_code >= 500:
        return "InferenceError"
    return "ValidationError"


def _translate_upstream_error(
    *,
    model: str,
    entry: dict[str, Any],
    request_id: str,
    status_code: int,
    upstream_body: dict[str, Any],
) -> JSONResponse:
    message = upstream_body.get("message") or upstream_body.get("error", {}).get("message") or "Upstream request failed."
    error_type = _map_http_status_to_error_type(status_code, upstream_body)
    payload = build_failed_response(
        model=model,
        service=entry.get("service", "unknown"),
        family=entry.get("family", "unknown"),
        error_type=error_type,
        message=str(message),
        request_id=request_id,
        details=upstream_body.get("details") or upstream_body.get("error", {}).get("details") or {},
    )
    gateway_status = status_code
    if status_code >= 500 and status_code not in (503, 504):
        gateway_status = 502
    return JSONResponse(status_code=gateway_status, content=payload)


def _request_id_from(raw_body: dict[str, Any], request: Request) -> str:
    header_request_id = request.headers.get("X-Request-ID")
    if header_request_id:
        return header_request_id
    body_request_id = raw_body.get("request_id")
    if body_request_id is not None:
        body_request_id = str(body_request_id).strip()
        if body_request_id:
            return body_request_id
    return uuid.uuid4().hex


def _gateway_public_base_from_request(request: Request) -> str:
    host = request.headers.get("host")
    if not host:
        return GATEWAY_PUBLIC_BASE_URL
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme or "http"
    return f"{proto}://{host}".rstrip("/")


def _gateway_output_url(output_url: Any, request: Request) -> Any:
    if not isinstance(output_url, str) or not output_url.strip():
        return output_url

    raw = output_url.strip()
    path = raw
    if raw.startswith("http://") or raw.startswith("https://"):
        try:
            path = httpx.URL(raw).path
        except Exception:
            return output_url

    marker = "/outputs/"
    marker_index = path.find(marker)
    if marker_index < 0:
        return output_url

    output_path = path[marker_index:]
    return f"{_gateway_public_base_from_request(request)}{output_path}"


def _rewrite_output_urls(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    rewritten = dict(payload)
    for key in ("output_url", "outputUrl", "public_output_url", "publicOutputUrl"):
        if key in rewritten:
            rewritten[key] = _gateway_output_url(rewritten[key], request)
    return rewritten


def _forward_payload_from(raw_body: dict[str, Any], *, model_id: str, include_model: bool) -> dict[str, Any]:
    nested_input = raw_body.get("input")
    nested_parameters = raw_body.get("parameters")
    uses_nested_contract = "input" in raw_body or "parameters" in raw_body

    if not uses_nested_contract:
        forward_payload = {key: value for key, value in raw_body.items() if key not in {"model", "request_id"}}
    else:
        if nested_input is None:
            nested_input = {}
        if nested_parameters is None:
            nested_parameters = {}
        if not isinstance(nested_input, dict):
            raise ValueError("input: Must be an object")
        if not isinstance(nested_parameters, dict):
            raise ValueError("parameters: Must be an object")

        forward_payload = {
            key: value
            for key, value in raw_body.items()
            if key not in {"model", "input", "parameters", "request_id"}
        }
        forward_payload.update(nested_input)
        forward_payload.update(nested_parameters)

    if include_model:
        forward_payload["model"] = model_id
    return forward_payload


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError):
    request_id = uuid.uuid4().hex
    first = exc.errors()[0] if exc.errors() else {}
    loc = ".".join(str(part) for part in first.get("loc", []) if part not in ("body",))
    message = first.get("msg", "Invalid request body.")
    if loc:
        message = f"{loc}: {message}"
    payload = build_failed_response(
        model="unknown",
        service="model-gateway",
        family="model-gateway",
        error_type="ValidationError",
        message=message,
        request_id=request_id,
        details={"errors": exc.errors()},
    )
    return JSONResponse(status_code=422, content=payload)


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=gateway_metrics.render(), media_type=gateway_metrics.METRICS_CONTENT_TYPE)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "model-gateway",
        "registry_path": str(REGISTRY_PATH),
        "created_at": utc_now_iso(),
    }


@app.get("/models")
def models(claims: GatewayClaims = Depends(require_gateway_scope)):
    models = [
        model
        for model in _models_payload()
        # Discovery is scoped by task, not by model id: listing what this
        # gateway can run is a different privilege from being allowed to run
        # it. Generation stays gated per model by require_model_scope.
        if model["task"] in claims.permitted_tasks
    ]
    service_names = {model["service"] for model in models if model.get("service")}
    return {
        "models": models,
        "services": {
            name: service
            for name, service in _registry_services().items()
            if name in service_names
        },
        "gateway_public_base_url": GATEWAY_PUBLIC_BASE_URL,
    }


@app.post("/generate")
async def generate(request: Request, claims: GatewayClaims = Depends(require_gateway_scope)):
    gateway_metrics.requests_in_flight.inc()
    try:
        response = await _generate_impl(request, claims)
    finally:
        gateway_metrics.requests_in_flight.dec()

    model_id = "unknown"
    error_type = None
    try:
        body = json.loads(response.body)
        model_id = str(body.get("model") or body.get("model_id") or body.get("modelId") or "unknown")
        if response.status_code >= 400:
            error_type = str((body.get("error") or {}).get("type") or "Unknown")
    except Exception:  # pragma: no cover -- metrics must never break the response path
        logger.warning("gateway_metrics_parse_failed request_path=%s", request.url.path)
    gateway_metrics.record_response(model_id, response.status_code, error_type)
    return response


async def _generate_impl(request: Request, claims: GatewayClaims):
    try:
        raw_body = await request.json()
    except ValueError:
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        payload = build_failed_response(
            model="unknown",
            service="model-gateway",
            family="model-gateway",
            error_type="ValidationError",
            message="Request body must be valid JSON.",
            request_id=request_id,
        )
        return JSONResponse(status_code=422, content=payload)

    request_id = _request_id_from(raw_body if isinstance(raw_body, dict) else {}, request)
    if not isinstance(raw_body, dict):
        payload = build_failed_response(
            model="unknown",
            service="model-gateway",
            family="model-gateway",
            error_type="ValidationError",
            message="Request body must be a JSON object.",
            request_id=request_id,
        )
        return JSONResponse(status_code=422, content=payload)

    model_id = str(raw_body.get("model", "")).strip()
    if not model_id:
        payload = build_failed_response(
            model="unknown",
            service="model-gateway",
            family="model-gateway",
            error_type="ValidationError",
            message="model: Field required",
            request_id=request_id,
        )
        return JSONResponse(status_code=422, content=payload)

    registry_entry = _registry_models().get(model_id)

    if registry_entry is None:
        payload = build_failed_response(
            model=model_id,
            service="model-gateway",
            family="model-gateway",
            error_type="UnknownModel",
            message=f"Unknown model '{model_id}'.",
            request_id=request_id,
            details={
                "available_models": sorted(
                    model_id
                    for model_id, entry in _registry_models().items()
                    if model_id in claims.permitted_model_ids
                    and str(entry.get("task", entry.get("modality", "")))
                    in claims.permitted_tasks
                )
            },
        )
        return JSONResponse(status_code=404, content=payload)

    require_model_scope(
        claims,
        str(registry_entry.get("task", registry_entry.get("modality", ""))),
        model_id,
    )

    target_endpoint = registry_entry["endpoint"]
    family = registry_entry.get("family", registry_entry.get("service", "unknown"))
    service_name = registry_entry.get("service", "unknown")

    if registry_entry.get("provider") == "ollama":
        started = time.perf_counter()
        logger.info(
            "gateway_ollama_request request_id=%s model=%s service=%s endpoint=%s",
            request_id,
            model_id,
            service_name,
            target_endpoint,
        )
        try:
            adapter_payload = await ollama.generate(
                model_id=model_id,
                entry=registry_entry,
                raw_body=raw_body,
                timeout_seconds=GATEWAY_TIMEOUT_SECONDS,
                request_id=request_id,
            )
        except ollama.OllamaAdapterError as exc:
            payload = build_failed_response(
                model=model_id,
                service=service_name,
                family=family,
                error_type="ServiceUnavailable" if exc.status_code in (503, 504) else "InferenceError",
                message=str(exc),
                request_id=request_id,
            )
            return JSONResponse(status_code=exc.status_code, content=payload)

        duration_ms = int((time.perf_counter() - started) * 1000)
        success_payload = build_success_response(adapter_payload, request_id=request_id, family=family)
        success_payload["duration_ms"] = duration_ms
        return JSONResponse(status_code=200, content=success_payload)

    if registry_entry.get("provider") == "vllm":
        started = time.perf_counter()
        logger.info(
            "gateway_vllm_request request_id=%s model=%s service=%s endpoint=%s",
            request_id,
            model_id,
            service_name,
            target_endpoint,
        )
        try:
            adapter_payload = await vllm.generate(
                model_id=model_id,
                entry=registry_entry,
                raw_body=raw_body,
                timeout_seconds=GATEWAY_TIMEOUT_SECONDS,
                request_id=request_id,
            )
        except vllm.VllmAdapterError as exc:
            payload = build_failed_response(
                model=model_id,
                service=service_name,
                family=family,
                error_type="ServiceUnavailable" if exc.status_code in (503, 504) else "InferenceError",
                message=str(exc),
                request_id=request_id,
            )
            return JSONResponse(status_code=exc.status_code, content=payload)

        duration_ms = int((time.perf_counter() - started) * 1000)
        success_payload = build_success_response(adapter_payload, request_id=request_id, family=family)
        success_payload["duration_ms"] = duration_ms
        return JSONResponse(status_code=200, content=success_payload)

    try:
        forward_payload = _forward_payload_from(
            raw_body,
            model_id=model_id,
            include_model=bool(registry_entry.get("include_model", target_endpoint.endswith("/generate"))),
        )
    except ValueError as exc:
        payload = build_failed_response(
            model=model_id,
            service="model-gateway",
            family="model-gateway",
            error_type="ValidationError",
            message=str(exc),
            request_id=request_id,
        )
        return JSONResponse(status_code=422, content=payload)

    started = time.perf_counter()
    logger.info(
        "gateway_request request_id=%s model=%s service=%s endpoint=%s",
        request_id,
        model_id,
        service_name,
        target_endpoint,
    )

    try:
        async with httpx.AsyncClient(timeout=GATEWAY_TIMEOUT_SECONDS, trust_env=False) as client:
            upstream = await client.post(
                target_endpoint,
                json=forward_payload,
                headers={"X-Request-ID": request_id, **backend_headers()},
            )
    except httpx.TimeoutException:
        payload = build_failed_response(
            model=model_id,
            service=service_name,
            family=family,
            error_type="ServiceUnavailable",
            message=f"Request timed out after {int(GATEWAY_TIMEOUT_SECONDS)} seconds.",
            request_id=request_id,
        )
        return JSONResponse(status_code=504, content=payload)
    except httpx.RequestError as exc:
        payload = build_failed_response(
            model=model_id,
            service=service_name,
            family=family,
            error_type="ServiceUnavailable",
            message=f"Could not reach service '{service_name}': {exc}",
            request_id=request_id,
        )
        return JSONResponse(status_code=503, content=payload)

    duration_ms = int((time.perf_counter() - started) * 1000)
    logger.info(
        "gateway_response request_id=%s model=%s service=%s status=%s duration_ms=%s",
        request_id,
        model_id,
        service_name,
        upstream.status_code,
        duration_ms,
    )

    try:
        upstream_body = upstream.json()
    except ValueError:
        upstream_body = {"message": upstream.text}

    if upstream.status_code >= 400:
        return _translate_upstream_error(
            model=model_id,
            entry=registry_entry,
            request_id=request_id,
            status_code=upstream.status_code,
            upstream_body=upstream_body if isinstance(upstream_body, dict) else {"message": str(upstream_body)},
        )

    if not isinstance(upstream_body, dict):
        upstream_body = {"result": upstream_body}
    upstream_body = _rewrite_output_urls(upstream_body, request)

    success_payload = build_success_response(upstream_body, request_id=request_id, family=family)
    success_payload.setdefault("model_id", model_id)
    success_payload.setdefault("modelId", model_id)
    success_payload["duration_ms"] = duration_ms
    if success_payload.get("status") in {"queued", "running", "processing"}:
        gateway_jobs[request_id] = {
            "request_id": request_id,
            "model": model_id,
            "status": success_payload.get("status"),
            "model_job_id": success_payload.get("model_job_id") or success_payload.get("job_id"),
            "response": success_payload,
            "updated_at": utc_now_iso(),
        }
        record_tenant_job(
            TenantGatewayJob(
                id=request_id,
                tenant_id=claims.tenant_id,
                model=model_id,
                status=success_payload.get("status"),
                model_job_id=success_payload.get("model_job_id") or success_payload.get("job_id"),
                response=success_payload,
                updated_at=utc_now_iso(),
            )
        )
        return JSONResponse(status_code=202, content=success_payload)
    return JSONResponse(status_code=200, content=success_payload)


ALLOWED_REF_AUDIO_EXT = {".wav", ".flac"}


@app.post("/uploads/audio")
async def upload_audio(
    request: Request,
    file: UploadFile = File(...),
    claims: GatewayClaims = Depends(require_gateway_scope),
):
    """Store a reference-audio clip for voice cloning; return its path + URL."""
    if not file.filename:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "error": {"code": "MISSING_FILENAME", "message": "Uploaded file is missing a filename.", "details": None},
            },
        )
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_REF_AUDIO_EXT:
        return JSONResponse(
            status_code=415,
            content={
                "success": False,
                "error": {
                    "code": "UNSUPPORTED_MEDIA_TYPE",
                    "message": "Only .wav or .flac reference audio is accepted.",
                    "details": None,
                },
            },
        )
    uploads_dir = OUTPUT_ROOT / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    stored_name = f"ref_{uuid.uuid4().hex}{ext}"
    dest = uploads_dir / stored_name
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    public_base = _gateway_public_base_from_request(request)
    return {"path": str(dest), "url": f"{public_base}/outputs/uploads/{stored_name}"}


def _unknown_job_response(job_id: str) -> JSONResponse:
    # Identical payload whether the job never existed or belongs to another
    # tenant, so a caller cannot distinguish "not found" from "not yours".
    payload = build_failed_response(
        model="unknown",
        service="model-gateway",
        family="model-gateway",
        error_type="UnknownJob",
        message=f"Unknown gateway job '{job_id}'.",
        request_id=job_id,
    )
    return JSONResponse(status_code=404, content=payload)


@app.get("/jobs/{job_id}")
def get_job(job_id: str, claims: GatewayClaims = Depends(require_gateway_scope)):
    job = get_tenant_job(claims.tenant_id, job_id)
    if job is None:
        return _unknown_job_response(job_id)
    # Same shape the old unscoped lookup returned (request_id/model/status/
    # model_job_id/response/updated_at), so existing consumers keep working.
    return {
        "request_id": job.id,
        "model": job.model,
        "status": job.status,
        "model_job_id": job.model_job_id,
        "response": job.response,
        "updated_at": job.updated_at,
    }


def _unknown_asset_response(asset_id: str) -> JSONResponse:
    payload = build_failed_response(
        model="unknown",
        service="model-gateway",
        family="model-gateway",
        error_type="UnknownAsset",
        message=f"Unknown gateway asset '{asset_id}'.",
        request_id=asset_id,
    )
    return JSONResponse(status_code=404, content=payload)


@app.post("/assets")
async def upload_asset(
    file: UploadFile = File(...),
    claims: GatewayClaims = Depends(require_gateway_scope),
):
    try:
        asset = await save_tenant_asset(claims.tenant_id, file)
    except AssetTooLargeError:
        payload = build_failed_response(
            model="unknown",
            service="model-gateway",
            family="model-gateway",
            error_type="AssetTooLarge",
            message="Uploaded asset exceeds the configured size limit.",
            request_id=uuid.uuid4().hex,
        )
        return JSONResponse(status_code=413, content=payload)
    return {
        "id": asset.id,
        "mime_type": asset.mime_type,
        "byte_length": asset.byte_length,
        "sha256": asset.sha256,
    }


@app.get("/assets/{asset_id}")
def get_asset_metadata(
    asset_id: str, claims: GatewayClaims = Depends(require_gateway_scope)
):
    asset = get_tenant_asset(claims.tenant_id, asset_id)
    if asset is None:
        return _unknown_asset_response(asset_id)
    return {
        "id": asset.id,
        "mime_type": asset.mime_type,
        "byte_length": asset.byte_length,
        "sha256": asset.sha256,
    }


DOCUMENT_RASTERIZER_URL = os.getenv("DOCUMENT_RASTERIZER_URL", "http://document-rasterizer:8130")


def _resolve_page_path(tenant_id: str, asset_id: str, page_index: int) -> Path:
    tenant_dir = (ASSETS_ROOT / tenant_id).resolve()
    if not str(tenant_dir).startswith(str(ASSETS_ROOT.resolve())):
        raise HTTPException(status_code=400, detail={"code": "INVALID_TENANT", "message": "Invalid tenant id"})
    page_path = (tenant_dir / f"{asset_id}-pages" / f"{page_index}.png").resolve()
    if not str(page_path).startswith(str(tenant_dir)):
        raise HTTPException(status_code=400, detail={"code": "INVALID_ASSET_ID", "message": "Invalid asset id"})
    if not page_path.is_file():
        raise HTTPException(status_code=404, detail={"code": "PAGE_NOT_FOUND", "message": "Page not found"})
    return page_path


@app.post("/documents/{asset_id}/rasterize")
async def rasterize_document(
    asset_id: str,
    body: dict,
    claims: GatewayClaims = Depends(require_gateway_scope),
):
    mime_type = body.get("mime_type")
    if not isinstance(mime_type, str) or not mime_type:
        raise HTTPException(status_code=422, detail={"code": "INVALID_INPUT", "message": "mime_type is required"})
    asset = get_tenant_asset(claims.tenant_id, asset_id)
    if asset is not None and asset.byte_length > MAX_ASSET_BYTES:
        raise HTTPException(status_code=413, detail={"code": "ASSET_TOO_LARGE", "message": "Document exceeds the size limit"})
    async with httpx.AsyncClient(timeout=GATEWAY_TIMEOUT_SECONDS, trust_env=False) as client:
        upstream = await client.post(
            f"{DOCUMENT_RASTERIZER_URL}/rasterize",
            json={"tenant_id": claims.tenant_id, "asset_id": asset_id, "mime_type": mime_type},
            headers=backend_headers(),
        )
    if upstream.status_code != 200:
        raise HTTPException(status_code=upstream.status_code, detail=upstream.json())
    upstream_body = upstream.json()
    pages = [
        {
            "page_index": page["page_index"],
            "status": page["status"],
            "width": page.get("width"),
            "height": page.get("height"),
            "error_code": page.get("error_code"),
            "error_message": page.get("error_message"),
        }
        for page in upstream_body["pages"]
    ]
    return {"status": upstream_body["status"], "pages": pages}


@app.get("/documents/{asset_id}/pages/{page_index}")
def get_document_page(
    asset_id: str,
    page_index: int,
    claims: GatewayClaims = Depends(require_gateway_scope),
):
    page_path = _resolve_page_path(claims.tenant_id, asset_id, page_index)
    return FileResponse(page_path, media_type="image/png")


VIDEO_TASK = "video-analysis"
VIDEO_MODEL_ID = "yolox-s"
# Asset ids are uuid4 hex (assets.py); anything else can't name an asset and must
# not reach the backend URL.
_ASSET_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


def _video_failed(asset_id: str, error_type: str, message: str, status_code: int) -> JSONResponse:
    payload = build_failed_response(
        model=VIDEO_MODEL_ID,
        service="vision-video",
        family="vision-video",
        error_type=error_type,
        message=message,
        request_id=asset_id,
    )
    return JSONResponse(status_code=status_code, content=payload)


async def _call_vision_video(method: str, asset_id: str, path: str, claims: GatewayClaims, **kwargs):
    """Call vision-video for the token's tenant; a JSONResponse on any failure.
    Every 404 (missing, or another tenant's) is the same UnknownAsset reply."""
    if not _ASSET_ID.fullmatch(asset_id):
        return _unknown_asset_response(asset_id)
    service = _registry_services().get("vision-video") or {}
    base_url = str(service.get("base_url", "")).rstrip("/")
    if not base_url:
        return _video_failed(asset_id, "ServiceUnavailable", "vision-video is not in the registry.", 503)
    try:
        async with httpx.AsyncClient(timeout=GATEWAY_TIMEOUT_SECONDS, trust_env=False) as client:
            upstream = await getattr(client, method)(
                f"{base_url}/videos/{asset_id}/{path}",
                params={"tenant_id": claims.tenant_id},
                headers=backend_headers(),
                **kwargs,
            )
    except httpx.TimeoutException:
        return _video_failed(asset_id, "ServiceUnavailable", "vision-video timed out.", 504)
    except httpx.RequestError as exc:
        return _video_failed(asset_id, "ServiceUnavailable", f"Could not reach vision-video: {exc}", 503)
    if upstream.status_code == 404:
        return _unknown_asset_response(asset_id)
    if upstream.status_code != 200:
        try:
            body = upstream.json()
        except ValueError:
            body = {}
        code = body.get("code") if isinstance(body, dict) else None
        message = body.get("message") if isinstance(body, dict) else None
        status = upstream.status_code if upstream.status_code < 500 else 502
        return _video_failed(asset_id, str(code or "InferenceError"), str(message or "vision-video failed."), status)
    return upstream


@app.post("/videos/{asset_id}/analyze")
async def analyze_video(asset_id: str, body: dict, claims: GatewayClaims = Depends(require_gateway_scope)):
    require_model_scope(claims, VIDEO_TASK, str(body.get("model") or VIDEO_MODEL_ID))
    forward = {key: value for key, value in body.items() if key != "tenant_id"}
    upstream = await _call_vision_video("post", asset_id, "analyze", claims, json=forward)
    if isinstance(upstream, JSONResponse):
        return upstream
    return upstream.json()


@app.get("/videos/{asset_id}/frames/{index}")
async def get_video_frame(asset_id: str, index: int, claims: GatewayClaims = Depends(require_gateway_scope)):
    if VIDEO_TASK not in claims.permitted_tasks:
        raise GatewayAuthError(403, "GATEWAY_SCOPE_DENIED")
    upstream = await _call_vision_video("get", asset_id, f"frames/{index}", claims)
    if isinstance(upstream, JSONResponse):
        return upstream
    return Response(content=upstream.content, media_type="image/png")


COMMERCIAL_PLANNER_URL = os.getenv("COMMERCIAL_PLANNER_URL", "http://commercial-planner:8127")
COMMERCIAL_PLANNER_PROVIDERS = {"openai", "anthropic"}


@app.post("/plan/{provider}")
async def plan_with_commercial_provider(
    provider: str,
    body: dict,
    claims: GatewayClaims = Depends(require_gateway_scope),
):
    if provider not in COMMERCIAL_PLANNER_PROVIDERS:
        raise HTTPException(
            status_code=404,
            detail={"code": "UNKNOWN_PROVIDER", "message": f"No commercial planner for provider '{provider}'"},
        )
    async with httpx.AsyncClient(timeout=GATEWAY_TIMEOUT_SECONDS, trust_env=False) as client:
        try:
            upstream = await client.post(
                f"{COMMERCIAL_PLANNER_URL}/generate/plan/{provider}",
                json=body,
            )
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=503,
                detail={"code": "PROVIDER_UNAVAILABLE", "message": f"commercial-planner unreachable: {exc}"},
            ) from exc
    if upstream.status_code != 200:
        raise HTTPException(status_code=upstream.status_code, detail=upstream.json())
    return upstream.json()
