"""Guarded workarounds for regressions in third-party libraries; each documents when it applies and does nothing otherwise."""

from __future__ import annotations


def patch_cuda_stream_capture_probe() -> bool:
    """Skip transformers' CUDA-graph probe when there is no CUDA device; returns whether the patch was applied.

    transformers >= 5.25 calls torch.cuda.is_current_stream_capturing() each time a ModelOutput is created. With a CUDA-built torch
    and no CUDA device or driver (a CPU-only machine, CI) that call segfaults (seen with torch 2.15 and transformers 5.25-5.26).
    Without a device nothing can be capturing, so the probe is replaced by a function returning False. With a CUDA device the
    original probe is kept.
    """
    try:
        import torch
    except ImportError:  # nothing to patch without torch
        return False

    if torch.cuda.is_available():
        return False
    try:
        from transformers.utils import import_utils
    except ImportError:
        return False
    if not hasattr(import_utils, "is_cuda_stream_capturing"):
        return False
    import_utils.is_cuda_stream_capturing = lambda: False
    return True
