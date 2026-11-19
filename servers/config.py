"""Shared configuration, paths, and runtime helpers for the combined model server.

Importing this module loads the .env files and sets HF cache env vars, so it
must be imported before any runner module that reads those vars at import time.
"""
from __future__ import annotations

import os
import secrets
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from common import APIError

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / ".env")

HF_HOME = Path(os.getenv("HF_HOME", BASE_DIR.parent / "models" / "hf-cache")).resolve()
HF_HUB_CACHE = Path(os.getenv("HF_HUB_CACHE", HF_HOME / "hub")).resolve()

OUTPUT_ROOT = Path(os.getenv("OUTPUT_ROOT", BASE_DIR.parent / "outputs")).resolve()
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "http://localhost:8001").rstrip("/")
INFERENCE_TIMEOUT_SECONDS = float(os.getenv("INFERENCE_TIMEOUT_SECONDS", "300"))

IMAGE_OUTPUT_DIR = OUTPUT_ROOT / "images"
AUDIO_OUTPUT_DIR = OUTPUT_ROOT / "audio"
VIDEO_OUTPUT_DIR = OUTPUT_ROOT / "videos"

HF_HOME.mkdir(parents=True, exist_ok=True)
HF_HUB_CACHE.mkdir(parents=True, exist_ok=True)
IMAGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
VIDEO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(HF_HOME)
os.environ["HF_HUB_CACHE"] = str(HF_HUB_CACHE)

PROMPT_MAX_LENGTH = 4000
TTS_TEXT_MAX_LENGTH = 12000
TTA_TEXT_MAX_LENGTH = 4000
IMAGE_MIN_SIZE = 512
IMAGE_MAX_SIZE = 2048
IMAGE_SIZE_STEP = 8
MAX_SEED = 2_147_483_647
MAX_NUM_IMAGES = 1
STABLE_AUDIO_MIN_DURATION_SECONDS = 1
STABLE_AUDIO_MAX_DURATION_SECONDS = 47
WAV_ONLY_PATTERN = "^(wav)$"
VIDEO_MIN_SIZE = 256
VIDEO_MAX_SIZE = 1024
VIDEO_SIZE_STEP = 8
VIDEO_MAX_FRAMES = 257

KOKORO_LANGUAGE_TO_CODE = {
    "en": "a",
    "en-us": "a",
    "en-gb": "b",
    "es": "e",
    "fr": "f",
    "fr-fr": "f",
    "hi": "h",
    "it": "i",
    "ja": "j",
    "pt": "p",
    "pt-br": "p",
    "zh": "z",
    "zh-cn": "z",
}


def _output_url(subdir: str, file_name: str) -> str:
    return f"/outputs/{subdir}/{file_name}"


def _public_output_url(relative_output_url: str) -> str:
    return f"{PUBLIC_BASE_URL}{relative_output_url}"


def _resolve_seed(random_seed: bool, seed: Optional[int]) -> int:
    if random_seed:
        return secrets.randbelow(MAX_SEED + 1)
    if seed is None:
        raise APIError(
            code="VALIDATION_ERROR",
            message="seed is required when random_seed is false.",
            status_code=422,
            details={"seed": "Provide seed or set random_seed=true."},
        )
    return int(seed)


_CUDA_FAILURE_MARKERS = (
    "out of memory",
    "cublas_status_not_supported",
    "cublas_status_alloc_failed",
    "device-side assert",
    "cudaerrorassert",
)


def _visible_gpu_tokens() -> list[str]:
    raw = os.getenv("CUDA_VISIBLE_DEVICES") or os.getenv("NVIDIA_VISIBLE_DEVICES") or ""
    if raw.strip() and raw.strip().lower() not in {"all", "none", "void"}:
        tokens = [item.strip() for item in raw.split(",") if item.strip()]
        if all(token.isdigit() for token in tokens):
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                all_uuids = [line.strip() for line in result.stdout.splitlines() if line.strip()]
                return [all_uuids[int(token)] for token in tokens]
            except (IndexError, ValueError, OSError, subprocess.SubprocessError):
                return []
        return tokens
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def require_workload_gpu(env_name: str, visible_devices: list[str] | None = None) -> str:
    target_uuid = os.getenv(env_name)
    if not target_uuid:
        raise RuntimeError(f"{env_name} must be configured for a pinned workload")
    visible = _visible_gpu_tokens() if visible_devices is None else visible_devices
    if target_uuid not in visible:
        raise RuntimeError(f"{env_name}={target_uuid} is not visible to the combined server")
    return target_uuid


if os.getenv("IMAGE_GPU_UUID") or os.getenv("VIDEO_GPU_UUID"):
    require_workload_gpu("IMAGE_GPU_UUID")
    require_workload_gpu("VIDEO_GPU_UUID")


_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".ckpt", ".pth", ".gguf")

# Weights are only part of the footprint: activations, the text encoder's
# working set and the VAE decode buffer all sit on top. Measured against the
# models on this host, ~1.4x weights is a workable floor for a normal
# model-offload load, and below ~0.6x even sequential offload struggles.
_NORMAL_LOAD_HEADROOM = 1.4
_SEQUENTIAL_LOAD_HEADROOM = 0.6


def _dir_weight_bytes(path: str) -> int:
    """Weights directly in one component folder, counting each tensor once.

    A component ships the same tensors in several formats (.safetensors and
    .bin, sharded and not); summing all of them double-counts, so prefer
    safetensors and fall back to the other formats only when absent.
    """
    try:
        names = [n for n in os.listdir(path) if n.endswith(_WEIGHT_SUFFIXES)]
    except OSError:
        return 0
    safetensors = [n for n in names if n.endswith(".safetensors")]
    chosen = safetensors or names
    total = 0
    for name in chosen:
        try:
            total += os.path.getsize(os.path.join(path, name))
        except OSError:
            continue
    return total


def _model_weight_bytes(owner) -> int:
    """Footprint proxy: the weights this pipeline will actually load.

    Walking the whole folder is wrong -- several model directories also hold
    loose alternative checkpoints (LTX keeps 0.9.7/0.9.8, dev/distilled and
    fp8 variants side by side, 237GB in total). Counting those made the budget
    check reject models that fit comfortably, so follow model_index.json and
    count only the components of the pipeline being loaded.

    A runner whose files cannot be inferred from its folder (one checkpoint out
    of many, plus parts of another model) lists them in weight_files().
    """
    weight_files = getattr(owner, "weight_files", None)
    if callable(weight_files):
        return sum(os.path.getsize(f) for f in weight_files() if os.path.isfile(f))

    path = getattr(owner, "model_path", None)
    if not path or not os.path.isdir(path):
        return 0

    index_path = os.path.join(path, "model_index.json")
    if os.path.isfile(index_path):
        try:
            import json

            with open(index_path) as handle:
                index = json.load(handle)
        except Exception:
            index = {}
        total = 0
        for name, value in index.items():
            if name.startswith("_") or not isinstance(value, (list, tuple)):
                continue
            component_dir = os.path.join(path, name)
            if os.path.isdir(component_dir):
                total += _dir_weight_bytes(component_dir)
        if total > 0:
            return total

    # Not a diffusers pipeline layout (a plain transformers checkpoint, say):
    # count the top level only, never sibling directories.
    return _dir_weight_bytes(path)


def _free_vram_bytes() -> int:
    """Memory this process can actually use for the next load.

    mem_get_info() reports driver-level free memory, which excludes blocks
    PyTorch has reserved but is no longer using -- memory the next allocation
    would happily reuse. Counting only the driver's number makes the budget
    look far tighter than it is and rejects models that would in fact fit, so
    add back the reserved-but-unallocated slack.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return 0
        free, _total = torch.cuda.mem_get_info()
        reusable = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        return int(free) + max(0, int(reusable))
    except Exception:
        return 0


def _check_memory_budget(owner) -> None:
    """Decide before loading whether this model can fit on the current device.

    Without this the server only discovers a model does not fit by raising
    CUDA OOM part-way through generation -- one model burned 936s of GPU time
    before failing. Checking first turns that into either a slower load that
    finishes, or an immediate, actionable error.
    """
    needed = _model_weight_bytes(owner)
    if needed <= 0:
        return  # Unknown footprint (remote weights, odd layout): proceed as before.
    free = _free_vram_bytes()
    if free <= 0:
        return
    gib = 1024 ** 3
    try:
        from runners import gpu_utils
    except Exception:
        gpu_utils = None

    if free >= needed * _NORMAL_LOAD_HEADROOM:
        if gpu_utils:
            gpu_utils.set_prefer_sequential_offload(False)
        return
    if free >= needed * _SEQUENTIAL_LOAD_HEADROOM:
        print(
            f"memory budget: {free / gib:.1f}GiB free vs {needed / gib:.1f}GiB of weights; "
            "loading with sequential offload"
        )
        if gpu_utils:
            gpu_utils.set_prefer_sequential_offload(True)
        return

    # An estimate larger than the card itself means the measurement is wrong,
    # not the model -- a stray checkpoint in the folder, a shared directory.
    # Never let a bad estimate reject a model that has been running fine; try
    # the load with sequential offload and let a real OOM speak for itself.
    try:
        import torch

        _free, total = torch.cuda.mem_get_info()
    except Exception:
        total = 0
    if total and needed > total:
        print(
            f"memory budget: estimate {needed / gib:.1f}GiB exceeds the card's "
            f"{total / gib:.1f}GiB, so it is unreliable; attempting sequential offload anyway"
        )
        if gpu_utils:
            gpu_utils.set_prefer_sequential_offload(True)
        return
    raise APIError(
        "INSUFFICIENT_GPU_MEMORY",
        f"Not enough GPU memory for this model: {needed / gib:.1f}GiB of weights "
        f"need at least {needed * _SEQUENTIAL_LOAD_HEADROOM / gib:.1f}GiB free, "
        f"but only {free / gib:.1f}GiB is available on this device.",
        507,
    )


def _free_other_cached_pipelines(keep) -> int:
    """Drop every cached pipeline except the runner about to generate.

    Nothing evicts between *successful* generations, so cycling models leaves
    one resident pipeline per model visited. That exhausts the card for later
    models, and -- because the image and video GPUs are shared with
    flux2_server and magi_server -- starves other processes' models too.
    Keeping only the runner we are about to use holds VRAM at roughly one
    pipeline, at the cost of a reload when a caller switches back.
    """
    return _free_all_cached_pipelines(keep=keep)


def _detach_offload_hooks(pipe) -> None:
    """Release accelerate's offload hooks before dropping a pipeline.

    enable_model_cpu_offload() installs hooks that hold their own references to
    the submodules, so setting runner.pipe = None frees the pipeline object
    while accelerate keeps ~40GB of weights alive on the card. Detaching the
    hooks first is what actually returns the memory.
    """
    if pipe is None:
        return
    for method in ("maybe_free_model_hooks", "remove_all_hooks"):
        fn = getattr(pipe, method, None)
        if fn is None:
            continue
        try:
            fn()
        except Exception:
            pass
    try:
        import torch
        from accelerate.hooks import remove_hook_from_module

        components = getattr(pipe, "components", None)
        if isinstance(components, dict):
            for component in components.values():
                if isinstance(component, torch.nn.Module):
                    try:
                        remove_hook_from_module(component, recurse=True)
                    except Exception:
                        continue
    except Exception:
        pass


def _holds_gpu_model(value) -> bool:
    """A torch module or a diffusers pipeline (anything with a components dict)."""
    try:
        import torch

        if isinstance(value, torch.nn.Module):
            return True
    except Exception:
        pass
    return isinstance(getattr(value, "components", None), dict)


def _free_all_cached_pipelines(keep=None) -> int:
    """Drop every cached GPU pipeline so the next load starts clean.

    Runners cache their pipeline on self.pipe (or self.model) and never
    evict, so cycling through models eventually exhausts VRAM. Called when a
    CUDA-level failure is detected; the failed request is retried once after.

    Also re-arms _set_least_loaded_cuda_device()'s one-time pin: with every
    pipeline gone, the device it picked is no longer "in use" by anything, so
    the retried request (and any cold loads after it) can rebalance onto
    whichever GPU is actually least loaded now, instead of piling everything
    back onto the same already-saturated device.
    """
    import gc
    import sys

    freed = 0
    for name, module in list(sys.modules.items()):
        if not name.startswith(("runners.", "routes.")) or module is None:
            continue
        for attr in vars(module).values():
            if keep is not None and attr is keep:
                continue
            # Runners expose load_model(), not load(): matching only "load"
            # freed nothing, so the OOM retry below re-ran against exactly
            # the same full VRAM and every cycled model failed in turn.
            if isinstance(attr, type) or not (hasattr(attr, "load") or hasattr(attr, "load_model")):
                continue
            # Not just pipe/model/tts: SDXL keeps an img2img pipeline sharing the
            # UNet, Kandinsky/Würstchen a prior and decoder. Any slot left behind
            # keeps its weights on the card (13.6GiB after SDXL img2img).
            for slot, value in list(vars(attr).items()):
                if value is not None and (slot in ("pipe", "model", "tts") or _holds_gpu_model(value)):
                    _detach_offload_hooks(value)
                    setattr(attr, slot, None)
                    freed += 1
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            for device_index in range(torch.cuda.device_count()):
                with torch.cuda.device(device_index):
                    torch.cuda.empty_cache()
    except Exception:
        pass
    if freed:
        global _least_loaded_cuda_device_pinned
        _least_loaded_cuda_device_pinned = False
    return freed


def _is_cuda_failure(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in _CUDA_FAILURE_MARKERS)


_least_loaded_cuda_device_pinned = False


def _set_least_loaded_cuda_device() -> None:
    """Point the default 'cuda' device at the GPU with the most free memory.

    Runners load with .to('cuda'), which resolves to the current device
    (default 0). GPU 0 is often crowded by other tenants on this shared host,
    so rebind before the first generation this process handles.

    Only runs once per process (guarded by the module-level flag below), not
    once per request. _run_with_timeout submits each request to a brand-new
    ThreadPoolExecutor thread, so calling torch.cuda.set_device() on every
    request rebinds the *ambient* current device out from under any
    already-loaded, accelerate-CPU-offloaded pipeline: those pipelines'
    offload hooks resolve their execution device from torch.cuda.current_device()
    at generate() time, not from the device they were originally loaded on. A
    later request picking a different "least loaded" GPU then makes the
    pipeline try to materialize its offloaded (meta) weights onto a device it
    was never dispatched to, raising "weight is on the meta device" /
    "Cannot copy out of meta tensor" -- reproduced across every diffusers-based
    image and video model on this host. Pinning once keeps every already-cached
    pipeline's device stable for the lifetime of the process, matching what
    this function's callers already assume.
    """
    global _least_loaded_cuda_device_pinned
    if _least_loaded_cuda_device_pinned:
        return
    try:
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            return
        free_by_device = []
        for device_index in range(torch.cuda.device_count()):
            free, _total = torch.cuda.mem_get_info(device_index)
            free_by_device.append((free, device_index))
        torch.cuda.set_device(max(free_by_device)[1])
    except Exception:
        pass
    finally:
        _least_loaded_cuda_device_pinned = True


def _set_workload_cuda_device(env_name: str) -> None:
    visible = _visible_gpu_tokens()
    target_uuid = require_workload_gpu(env_name, visible)
    device_index = visible.index(target_uuid)
    import torch

    if not torch.cuda.is_available() or device_index >= torch.cuda.device_count():
        raise RuntimeError(f"{env_name} target {target_uuid} has no usable CUDA device")
    torch.cuda.set_device(device_index)


# Multiple concurrent /generate requests each get their own ThreadPoolExecutor
# thread here, so without serialization they run truly in parallel and
# compete for the same handful of GPUs -- observed causing CUDA OOM, tensor
# device mismatches, and outright crashes (\"stack expects a non-empty
# TensorList\") on heavy models like the 14B Wan variants. One generation at
# a time keeps every request's view of \"the GPU\" consistent; concurrent
# requests simply queue.
_generation_lock = threading.Lock()


def _run_with_timeout(
    func,
    *args,
    timeout_seconds: float = INFERENCE_TIMEOUT_SECONDS,
    gpu_uuid_env: str | None = None,
    **kwargs,
):
    def _target():
        with _generation_lock:
            if gpu_uuid_env:
                _set_workload_cuda_device(gpu_uuid_env)
            else:
                _set_least_loaded_cuda_device()
            owner = getattr(func, "__self__", None)
            if owner is not None:
                _free_other_cached_pipelines(owner)
                # Check after eviction, so the budget reflects the memory this
                # request will actually have rather than what the last model
                # left behind.
                _check_memory_budget(owner)
            return func(*args, **kwargs)

    def _submit_once():
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_target)
            try:
                return future.result(timeout=timeout_seconds)
            except FuturesTimeoutError as exc:
                raise APIError(
                    code="TIMEOUT",
                    message=f"Generation timed out after {int(timeout_seconds)} seconds.",
                    status_code=504,
                ) from exc

    try:
        return _submit_once()
    except APIError:
        raise
    except Exception as exc:  # noqa: BLE001
        if not _is_cuda_failure(exc):
            raise
        freed = _free_all_cached_pipelines()
        print(f"CUDA failure detected; freed {freed} cached pipelines, retrying once. Original error: {str(exc)[:200]}")
        return _submit_once()
