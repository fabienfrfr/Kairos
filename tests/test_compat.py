import subprocess
import sys

import pytest
import torch

from kairos import _compat


def test_probe_is_replaced_only_without_a_cuda_device(monkeypatch):
    from transformers.utils import import_utils

    original = import_utils.is_cuda_stream_capturing
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert _compat.patch_cuda_stream_capture_probe() is False and import_utils.is_cuda_stream_capturing is original
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(import_utils, "is_cuda_stream_capturing", original)
    assert _compat.patch_cuda_stream_capture_probe() is True and import_utils.is_cuda_stream_capturing() is False


@pytest.mark.skipif(torch.cuda.is_available(), reason="only meaningful without a CUDA device")
def test_importing_kairos_makes_transformers_tracing_probe_safe_on_cpu():
    code = "import kairos; from transformers.utils.import_utils import is_tracing; print(is_tracing())"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0 and result.stdout.strip().endswith("False"), result.stderr[-300:]


def test_import_does_not_require_torch(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_torch(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("no torch")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_torch)
    assert _compat.patch_cuda_stream_capture_probe() is False
