import os


def visible_cuda_devices() -> list[str]:
    raw = os.getenv("CUDA_VISIBLE_DEVICES") or os.getenv("NVIDIA_VISIBLE_DEVICES") or ""
    if raw.strip().lower() in ("", "all"):
        try:
            import torch
            if torch.cuda.is_available():
                return [str(i) for i in range(torch.cuda.device_count())]
        except Exception:
            return []
    return [part.strip() for part in raw.split(",") if part.strip() and part.strip().lower() not in ("none", "void")]


def has_multiple_cuda_devices() -> bool:
    try:
        import torch
        return torch.cuda.is_available() and torch.cuda.device_count() > 1
    except Exception:
        return False


# config._run_with_timeout sets this when its pre-load budget check finds the
# card too tight for a normal model-offload load. Sequential offload keeps only
# the active submodule resident: slower, but it finishes instead of OOMing
# part-way through. Reset per request by the caller.
_prefer_sequential_offload = False


def set_prefer_sequential_offload(value: bool) -> None:
    global _prefer_sequential_offload
    _prefer_sequential_offload = bool(value)


def maybe_enable_multi_gpu(pipe):
    # reset_device_map() moves every component to CPU (diffusers 0.36), so a
    # pipeline loaded with device_map="balanced" has to be put back on a GPU
    # afterwards or the whole generation silently runs on CPU at ~100s/step.
    # enable_model_cpu_offload() resolves its execution device from
    # torch.cuda.current_device(), which config._set_workload_cuda_device()
    # has already pinned to the image or video GPU for this request.
    if hasattr(pipe, "reset_device_map"):
        pipe.reset_device_map()
    device = _current_cuda_device()
    if _prefer_sequential_offload and hasattr(pipe, "enable_sequential_cpu_offload"):
        try:
            pipe.enable_sequential_cpu_offload(device=device) if device else pipe.enable_sequential_cpu_offload()
        except TypeError:
            pipe.enable_sequential_cpu_offload()
        _enable_memory_savers(pipe)
        return pipe
    if hasattr(pipe, "enable_model_cpu_offload"):
        # Without an explicit device the hook binds to cuda:0, which puts video
        # work on the image GPU and re-crowds the card model_server pinned away
        # from.
        try:
            pipe.enable_model_cpu_offload(device=device) if device else pipe.enable_model_cpu_offload()
        except TypeError:
            pipe.enable_model_cpu_offload()
    elif hasattr(pipe, "to"):
        pipe.to(device or "cuda")
    _enable_memory_savers(pipe)
    return pipe


def _enable_memory_savers(pipe) -> None:
    """Decode in tiles rather than all at once.

    Video decode holds every frame of the batch at full resolution, which is
    what actually exhausts the card on the larger models -- the weights fit
    fine. Tiling and slicing trade a little decode time for a large drop in
    peak memory, and both are no-ops on pipelines that lack them.
    """
    for method in ("enable_vae_tiling", "enable_vae_slicing", "enable_attention_slicing"):
        fn = getattr(pipe, method, None)
        if fn is None:
            continue
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            print(f"{method} unavailable on {type(pipe).__name__}: {exc}")


def _current_cuda_device():
    """The device config._set_workload_cuda_device() pinned for this request."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        return torch.device("cuda", torch.cuda.current_device())
    except Exception:
        return None
