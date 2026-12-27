import copy
import importlib.util
import json
import math
import os
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

import kairos.pipeline as pipeline_module
from kairos.dataset import pack_multimodal_data
from kairos.modeling import KairosConfig, KairosDiffusionFM
from kairos.pipeline import (
    DataConfig,
    KairosMultimodalPipeline,
    TrainConfig,
    _bf16_hardware_available,
    _resolve_amp_dtype,
)
from kairos.stability import cache_is_finite
from kairos.tokenizer import Modality
from kairos.utils import TrainingSummary, count_parameters


@pytest.fixture(autouse=True)
def _cuda_build_without_hip(monkeypatch):
    # amp tests simulate NVIDIA GPUs; a ROCm torch build (hip set) must not change their outcome
    monkeypatch.setattr(torch.version, "hip", None)


def make_example(modality, caption=None, source="test", **fields):
    """Build a generic-schema row: numpy-array fields go into `data`, everything else into."""
    arrays = {k: v for k, v in fields.items() if isinstance(v, np.ndarray)}
    meta = {k: v for k, v in fields.items() if not isinstance(v, np.ndarray)}
    return {
        "modality": modality,
        "caption": caption,
        "source": source,
        "data": pack_multimodal_data(arrays) if arrays else None,
        "meta": json.dumps(meta) if meta else None,
    }


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def text_examples():
    return [
        {"modality": "text", "text": "Paris is the capital of France."},
        {"modality": "text", "text": "The Earth orbits the Sun."},
    ]


@pytest.fixture
def multimodal_examples(rng):
    return [
        make_example("image_caption", caption="a red square", image=rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)),
        make_example(
            "audio_caption",
            caption="a beep",
            audio=rng.uniform(-1, 1, 2000).astype(np.float32),
            sample_rate=4000,
        ),
        make_example("lidar", points=rng.uniform(-10, 10, (32, 4)).astype(np.float32)),
    ]


@pytest.fixture
def model_config():
    return KairosConfig(d_model=32, n_heads=4, n_layers=4, num_modalities=8, attnres_block_size=2, intermediate_size=64)


@pytest.fixture
def built_pipeline(tmp_path, model_config, text_examples, multimodal_examples):
    data_config = DataConfig(
        text_examples=text_examples,
        multimodal_examples=multimodal_examples,
        max_len=256,
        batch_size=2,
    )
    train_config = TrainConfig(epochs=1, save_every=3, run_dir=str(tmp_path / "run"))
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()
    return pipe


def test_build_wires_mask_curriculum_config_to_trainer(tmp_path, model_config, text_examples):
    """TrainConfig.mask_p_max / mask_reweight (MAE stage) must reach the underlying trainer."""
    data_config = DataConfig(text_examples=text_examples, max_len=64, batch_size=2)
    train_config = TrainConfig(
        epochs=1, save_every=3, run_dir=str(tmp_path / "run"), mask_p_max=0.3, mask_reweight=False
    )
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    assert pipe.hf_trainer.mask_p_max == 0.3
    assert pipe.hf_trainer.mask_reweight is False


def test_build_wires_mask_reweight_clip_to_trainer(tmp_path, model_config, text_examples):
    """TrainConfig.mask_reweight_clip must reach the underlying trainer, default and override alike."""
    data_config = DataConfig(text_examples=text_examples, max_len=64, batch_size=2)
    default_pipe = KairosMultimodalPipeline(
        model_config, data_config, TrainConfig(epochs=1, save_every=3, run_dir=str(tmp_path / "run_default"))
    )
    default_pipe.build()
    assert default_pipe.hf_trainer.mask_reweight_clip == 3.0

    train_config = TrainConfig(epochs=1, save_every=3, run_dir=str(tmp_path / "run_override"), mask_reweight_clip=None)
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()
    assert pipe.hf_trainer.mask_reweight_clip is None


def test_build_wires_self_conditioning_prob_to_trainer(tmp_path, model_config, text_examples):
    data_config = DataConfig(text_examples=text_examples, max_len=64, batch_size=2)
    train_config = TrainConfig(epochs=1, save_every=3, run_dir=str(tmp_path / "run"), self_conditioning_prob=0.75)
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    assert pipe.hf_trainer.self_conditioning_prob == 0.75


# --------------------------------------------------------------------------- AMP dtype
def test_resolve_amp_dtype_defaults_to_bf16_when_supported():
    assert _resolve_amp_dtype(None, bf16_supported=True) == torch.bfloat16


def test_resolve_amp_dtype_falls_back_to_fp16_when_bf16_unsupported():
    assert _resolve_amp_dtype(None, bf16_supported=False) == torch.float16


def test_resolve_amp_dtype_explicit_bf16_override_wins_even_if_unsupported():
    assert _resolve_amp_dtype("bf16", bf16_supported=False) == torch.bfloat16


def test_bf16_hardware_available_false_without_cuda(monkeypatch):
    monkeypatch.setattr(pipeline_module.torch.cuda, "is_available", lambda: False)
    assert _bf16_hardware_available() is False


def test_bf16_hardware_available_trusts_is_bf16_supported_alone_on_rocm(monkeypatch):
    monkeypatch.setattr(pipeline_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(pipeline_module.torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(pipeline_module.torch.version, "hip", "5.7.0")
    assert _bf16_hardware_available() is True


def test_bf16_hardware_available_requires_ampere_on_cuda(monkeypatch):
    monkeypatch.setattr(pipeline_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(pipeline_module.torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(pipeline_module.torch.version, "hip", None)
    monkeypatch.setattr(pipeline_module.torch.cuda, "get_device_capability", lambda *a, **k: (7, 5))
    assert _bf16_hardware_available() is False


def test_resolve_amp_dtype_explicit_fp16_override_wins_even_if_bf16_supported():
    assert _resolve_amp_dtype("fp16", bf16_supported=True) == torch.float16


def test_train_config_rejects_invalid_amp_dtype(tmp_path):
    with pytest.raises(ValueError, match="amp_dtype"):
        TrainConfig(epochs=1, run_dir=str(tmp_path / "run"), amp_dtype="fp8")


def test_pipeline_uses_bf16_when_cuda_reports_bf16_support(tmp_path, model_config, text_examples, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 0))
    pipe = _unbuilt_pipe(tmp_path, model_config, text_examples)

    assert pipe.amp_dtype == torch.bfloat16
    assert pipe.scaler.is_enabled() is False  # bf16 needs no loss scaling


def test_pipeline_falls_back_to_fp16_when_cuda_lacks_bf16_support(tmp_path, model_config, text_examples, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (7, 5))
    pipe = _unbuilt_pipe(tmp_path, model_config, text_examples)

    assert pipe.amp_dtype == torch.float16
    assert pipe.scaler.is_enabled() is True  # fp16 needs GradScaler


def test_pipeline_falls_back_to_fp16_on_t4_despite_is_bf16_supported_true(
    tmp_path, model_config, text_examples, monkeypatch
):
    """Regression test: T4 (SM75) reports is_bf16_supported()=True but has no bf16 tensor cores."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (7, 5))
    pipe = _unbuilt_pipe(tmp_path, model_config, text_examples)

    assert pipe.amp_dtype == torch.float16


def test_pipeline_amp_dtype_override_forces_bf16_on_old_hardware(tmp_path, model_config, text_examples, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (7, 5))
    pipe = _unbuilt_pipe(tmp_path, model_config, text_examples, amp_dtype="bf16")

    assert pipe.amp_dtype == torch.bfloat16
    assert pipe.scaler.is_enabled() is False


# -------------------------------------------------------- torch.compile / TF32
def _unbuilt_pipe(tmp_path, model_config, text_examples, **train_kwargs):
    data_config = DataConfig(text_examples=text_examples, max_len=64, batch_size=2)
    train_config = TrainConfig(epochs=1, save_every=3, run_dir=str(tmp_path / "run"), device="cpu", **train_kwargs)
    return KairosMultimodalPipeline(model_config, data_config, train_config)


def test_default_build_without_cuda_does_not_compile(built_pipeline):
    # compile_model=True by default, but sandbox/CI is CPU-only so nothing actually compiles
    assert built_pipeline.compiled is False
    assert built_pipeline.model_forward is built_pipeline.model


# needs a real CUDA device: transformers.TrainingArguments.build() calls set_device() too
_needs_real_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a real CUDA device")


_REAL_CUDA_IS_AVAILABLE = torch.cuda.is_available
_REAL_HAS_TRITON = importlib.util.find_spec("triton") is not None


@pytest.fixture(autouse=True)
def _pretend_triton_when_cuda_mocked(monkeypatch):
    """Compile-path tests mock CUDA availability; simulate Triton too on Windows without it."""
    if _REAL_HAS_TRITON:
        yield
        return
    real_find_spec = importlib.util.find_spec

    def _find_spec(name, *args, **kwargs):
        if name == "triton" and torch.cuda.is_available is not _REAL_CUDA_IS_AVAILABLE:
            return object()
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(pipeline_module.importlib.util, "find_spec", _find_spec)
    yield


@_needs_real_cuda
def test_build_compiles_model_forward_when_cuda_available(tmp_path, model_config, text_examples, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    pipe = _unbuilt_pipe(tmp_path, model_config, text_examples)

    pipe.build()

    assert pipe.compiled is True
    assert pipe.model_forward is not pipe.model


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a real CUDA device")
def test_compile_backend_unavailable_without_triton(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    assert pipeline_module._compile_backend_available() is False


@_needs_real_cuda
def test_compile_model_false_skips_compile_even_with_cuda(tmp_path, model_config, text_examples, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    pipe = _unbuilt_pipe(tmp_path, model_config, text_examples, compile_model=False)

    pipe.build()

    assert pipe.compiled is False
    assert pipe.model_forward is pipe.model


@pytest.fixture
def _restore_dynamo_scalar_capture():
    original = torch._dynamo.config.capture_scalar_outputs
    yield
    torch._dynamo.config.capture_scalar_outputs = original


@_needs_real_cuda
def test_build_enables_capture_scalar_outputs_when_compiling(
    tmp_path, model_config, text_examples, monkeypatch, _restore_dynamo_scalar_capture
):
    torch._dynamo.config.capture_scalar_outputs = False
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    pipe = _unbuilt_pipe(tmp_path, model_config, text_examples)

    pipe.build()

    # avoids the graph break on gather_active's data-dependent max_len().item()
    assert torch._dynamo.config.capture_scalar_outputs is True


@pytest.fixture
def _restore_dynamo_recompile_limit():
    original = torch._dynamo.config.recompile_limit
    yield
    torch._dynamo.config.recompile_limit = original


@_needs_real_cuda
def test_build_raises_recompile_limit_when_compiling(
    tmp_path, model_config, text_examples, monkeypatch, _restore_dynamo_recompile_limit
):
    torch._dynamo.config.recompile_limit = 8
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    pipe = _unbuilt_pipe(tmp_path, model_config, text_examples)

    pipe.build()

    # headroom for the 12 length buckets (+ grad_mode) to stabilize without eager fallback
    assert torch._dynamo.config.recompile_limit > 8


@pytest.fixture
def _restore_inductor_compile_threads():
    original = torch._inductor.config.compile_threads
    yield
    torch._inductor.config.compile_threads = original


@_needs_real_cuda
def test_build_forces_single_compile_thread_when_compiling(
    tmp_path, model_config, text_examples, monkeypatch, _restore_inductor_compile_threads
):
    torch._inductor.config.compile_threads = 8
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    pipe = _unbuilt_pipe(tmp_path, model_config, text_examples)

    pipe.build()

    # forces autotuning to run in-process (no subprocess pool) so it can be observed/relayed
    assert torch._inductor.config.compile_threads == 1


def test_build_leaves_compile_threads_untouched_without_cuda(
    tmp_path, model_config, text_examples, monkeypatch, _restore_inductor_compile_threads
):
    torch._inductor.config.compile_threads = 8
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pipe = _unbuilt_pipe(tmp_path, model_config, text_examples)

    pipe.build()

    assert torch._inductor.config.compile_threads == 8


@pytest.mark.slow
def test_build_and_train_actually_compile_on_cpu_when_forced(
    tmp_path, model_config, text_examples, multimodal_examples, monkeypatch
):
    """Forces the real compile path (no CUDA mock) so recompile-avoidance logic runs for real."""
    monkeypatch.setattr(pipeline_module, "_compile_backend_available", lambda: True)
    data_config = DataConfig(
        text_examples=text_examples, multimodal_examples=multimodal_examples, max_len=64, batch_size=2
    )
    train_config = TrainConfig(epochs=1, save_every=3, run_dir=str(tmp_path / "run"))
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    assert pipe.compiled is True
    assert pipe.eval_forward is not pipe.model_forward

    batch = next(iter(pipe.loader))
    loss = pipe.hf_trainer.compute_loss(pipe.model_forward, batch)

    assert torch.isfinite(loss)


@_needs_real_cuda
def test_build_gives_eval_a_separate_compiled_instance_from_train(tmp_path, model_config, text_examples, monkeypatch):
    """Separate instances keep grad_mode from becoming a recompile-triggering guard axis."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    pipe = _unbuilt_pipe(tmp_path, model_config, text_examples)

    pipe.build()

    assert pipe.eval_forward is not pipe.model_forward


def test_build_eval_forward_falls_back_to_model_forward_without_cuda(built_pipeline):
    # no compile on CPU -> nothing to isolate, both point at the same (uncompiled) forward
    assert built_pipeline.eval_forward is built_pipeline.model_forward


def test_build_leaves_capture_scalar_outputs_untouched_without_cuda(
    tmp_path, model_config, text_examples, monkeypatch, _restore_dynamo_scalar_capture
):
    torch._dynamo.config.capture_scalar_outputs = False
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pipe = _unbuilt_pipe(tmp_path, model_config, text_examples)

    pipe.build()

    assert pipe.compiled is False
    assert torch._dynamo.config.capture_scalar_outputs is False


@_needs_real_cuda
def test_build_enables_tf32_when_cuda_available(tmp_path, model_config, text_examples, monkeypatch):
    orig_matmul = torch.backends.cuda.matmul.allow_tf32
    orig_cudnn = torch.backends.cudnn.allow_tf32
    orig_precision = torch.get_float32_matmul_precision()
    try:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        pipe = _unbuilt_pipe(tmp_path, model_config, text_examples)

        pipe.build()

        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_matmul
        torch.backends.cudnn.allow_tf32 = orig_cudnn
        torch.set_float32_matmul_precision(orig_precision)


def test_build_leaves_tf32_untouched_without_cuda(tmp_path, model_config, text_examples, monkeypatch):
    orig_matmul = torch.backends.cuda.matmul.allow_tf32
    orig_cudnn = torch.backends.cudnn.allow_tf32
    try:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        pipe = _unbuilt_pipe(tmp_path, model_config, text_examples)

        pipe.build()

        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_matmul
        torch.backends.cudnn.allow_tf32 = orig_cudnn


@_needs_real_cuda
def test_optimizer_uses_fused_adamw_when_cuda_available(tmp_path, model_config, text_examples, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    pipe = _unbuilt_pipe(tmp_path, model_config, text_examples)

    pipe.build()

    assert pipe.optimizer.defaults["fused"] is True


def test_optimizer_is_not_fused_without_cuda(tmp_path, model_config, text_examples, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pipe = _unbuilt_pipe(tmp_path, model_config, text_examples)

    pipe.build()

    assert pipe.optimizer.defaults["fused"] is False


# --------------------------------------------------------------------- num_workers
def test_num_workers_explicit_override_is_respected(model_config, text_examples):
    data_config = DataConfig(text_examples=text_examples, max_len=64, batch_size=8, num_workers=2)
    pipe = KairosMultimodalPipeline(model_config, data_config, TrainConfig(run_dir="unused"))
    assert pipe._num_workers == 2


def test_num_workers_zero_when_batch_size_is_one(model_config, text_examples):
    data_config = DataConfig(text_examples=text_examples, max_len=64, batch_size=1)
    pipe = KairosMultimodalPipeline(model_config, data_config, TrainConfig(run_dir="unused"))
    assert pipe._num_workers == 0


def test_num_workers_default_caps_at_available_cpus(model_config, text_examples, monkeypatch):
    """Regression: a flat default of 4 workers can stall/hang on a 1-2 core machine."""
    import kairos.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod.os, "cpu_count", lambda: 1)
    data_config = DataConfig(text_examples=text_examples, max_len=64, batch_size=8)
    pipe = KairosMultimodalPipeline(model_config, data_config, TrainConfig(run_dir="unused"))
    assert pipe._num_workers == 0  # cpu_count - 1 == 0: main process only, no forking


def test_num_workers_default_never_exceeds_eight_on_a_big_machine(model_config, text_examples, monkeypatch):
    import kairos.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod.os, "cpu_count", lambda: 64)
    data_config = DataConfig(text_examples=text_examples, max_len=64, batch_size=8)
    pipe = KairosMultimodalPipeline(model_config, data_config, TrainConfig(run_dir="unused"))
    assert pipe._num_workers == 8


def test_num_workers_default_handles_cpu_count_none(model_config, text_examples, monkeypatch):
    """os.cpu_count() can return None; must not crash and must stay conservative."""
    import kairos.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod.os, "cpu_count", lambda: None)
    data_config = DataConfig(text_examples=text_examples, max_len=64, batch_size=8)
    pipe = KairosMultimodalPipeline(model_config, data_config, TrainConfig(run_dir="unused"))
    assert pipe._num_workers == 0


def test_build_loader_num_workers_matches_capped_value(tmp_path, model_config, text_examples, monkeypatch):
    """End-to-end: the built DataLoader must use the capped value, not a flat 4."""
    import kairos.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod.os, "cpu_count", lambda: 1)
    data_config = DataConfig(text_examples=text_examples, max_len=64, batch_size=8)
    train_config = TrainConfig(epochs=1, save_every=3, run_dir=str(tmp_path / "run"))
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    assert pipe.loader.num_workers == 0


@pytest.mark.slow
def test_training_converges_with_moe_enabled(tmp_path):
    # regression: use_moe=True used to NaN or block convergence; keep MoE small here
    model_config = KairosConfig(
        d_model=64, n_heads=4, n_layers=3, use_moe=True, num_local_experts=2, num_experts_per_tok=1
    )
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog " * 10}] * 8
    data_config = DataConfig(text_examples=texts, max_len=128, batch_size=2)
    train_config = TrainConfig(epochs=6, lr=1e-2, save_every=1000, run_dir=str(tmp_path / "run"), max_consecutive_nan=5)
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    logs = pipe.train(resume=False)

    assert pipe.skipped_nonfinite_steps == 0
    assert all(math.isfinite(row["loss"]) for row in logs)
    first_epochs_avg = sum(r["loss"] for r in logs if r["epoch"] <= 2) / sum(1 for r in logs if r["epoch"] <= 2)
    last_epochs_avg = sum(r["loss"] for r in logs if r["epoch"] > 4) / sum(1 for r in logs if r["epoch"] > 4)
    assert last_epochs_avg < first_epochs_avg


@pytest.mark.slow
def test_training_converges_with_attnres_block_size_four(tmp_path):
    # cover attnres_block_size=4 (defaults to 1 elsewhere)
    model_config = KairosConfig(d_model=64, n_heads=4, n_layers=3, attnres_block_size=4)
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog " * 10}] * 8
    data_config = DataConfig(text_examples=texts, max_len=128, batch_size=2)
    train_config = TrainConfig(epochs=6, lr=1e-2, save_every=1000, run_dir=str(tmp_path / "run"), max_consecutive_nan=5)
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    logs = pipe.train(resume=False)

    assert pipe.skipped_nonfinite_steps == 0
    assert all(math.isfinite(row["loss"]) for row in logs)


@pytest.mark.slow
def test_training_converges_with_moe_and_attnres_block_size_four(tmp_path):
    # regression: the exact MoE + attnres_block_size combination the user reported
    model_config = KairosConfig(
        d_model=64,
        n_heads=4,
        n_layers=3,
        use_moe=True,
        attnres_block_size=4,
        num_local_experts=2,
        num_experts_per_tok=1,
    )
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog " * 10}] * 8
    data_config = DataConfig(text_examples=texts, max_len=128, batch_size=2)
    train_config = TrainConfig(epochs=6, lr=1e-2, save_every=1000, run_dir=str(tmp_path / "run"), max_consecutive_nan=5)
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    logs = pipe.train(resume=False)

    assert pipe.skipped_nonfinite_steps == 0
    assert all(math.isfinite(row["loss"]) for row in logs)
    first_epochs_avg = sum(r["loss"] for r in logs if r["epoch"] <= 2) / sum(1 for r in logs if r["epoch"] <= 2)
    last_epochs_avg = sum(r["loss"] for r in logs if r["epoch"] > 4) / sum(1 for r in logs if r["epoch"] > 4)
    assert last_epochs_avg < first_epochs_avg


@pytest.mark.slow
def test_training_converges_at_realistic_width_shallow_depth(tmp_path):
    # full-width (d_model=768) but trimmed batch/epochs/seq-len to stay fast in CI
    model_config = KairosConfig(d_model=768, n_heads=12, n_layers=2)
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog "}] * 4
    data_config = DataConfig(text_examples=texts, max_len=32, batch_size=2)
    train_config = TrainConfig(epochs=2, lr=1e-3, save_every=1000, run_dir=str(tmp_path / "run"))
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    logs = pipe.train(resume=False)

    assert pipe.skipped_nonfinite_steps == 0
    assert all(math.isfinite(row["loss"]) for row in logs)
    first_epoch_avg = sum(r["loss"] for r in logs if r["epoch"] == 1) / sum(1 for r in logs if r["epoch"] == 1)
    last_epoch_avg = sum(r["loss"] for r in logs if r["epoch"] == 2) / sum(1 for r in logs if r["epoch"] == 2)
    assert last_epoch_avg < first_epoch_avg


def test_memory_gate_params_receive_gradient_during_train(tmp_path):
    model_config = KairosConfig(d_model=32, n_heads=2, n_layers=2, use_memory_gate=True)
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog"}] * 4
    data_config = DataConfig(text_examples=texts, max_len=32, batch_size=2)
    train_config = TrainConfig(epochs=2, lr=1e-2, save_every=1000, run_dir=str(tmp_path / "run"), max_consecutive_nan=5)
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    gate = pipe.model.memory_gate
    assert gate is not None
    before = [p.clone() for p in gate.parameters()]

    pipe.train(resume=False)

    after = [p.clone() for p in gate.parameters()]
    assert all(not torch.equal(b, a) for b, a in zip(before, after))


def test_memory_gate_is_noop_without_memory():
    from kairos.modeling import KairosMemoryGate

    gate = KairosMemoryGate(state_dim=16)
    state_t = torch.randn(3, 16)
    out = gate(state_t, memory=None)
    assert torch.equal(out, state_t)


def test_memory_gate_passes_through_single_memory_unchanged():
    from kairos.modeling import KairosMemoryGate

    gate = KairosMemoryGate(state_dim=16)
    state_t = torch.randn(3, 16)
    memory = torch.randn(1, 16)
    out = gate(state_t, memory=memory)
    assert torch.allclose(out, memory[0].expand_as(state_t))


def test_memory_gate_blends_across_multiple_memories():
    from kairos.modeling import KairosMemoryGate

    gate = KairosMemoryGate(state_dim=16)
    state_t = torch.randn(3, 16)
    memory = torch.randn(4, 16)
    out = gate(state_t, memory=memory)
    assert out.shape == state_t.shape
    assert not torch.allclose(out, memory[0].expand_as(state_t))
    assert not torch.equal(out, state_t)


def test_memory_gate_bottleneck_keeps_param_count_small():
    from kairos.modeling import KairosMemoryGate

    state_dim = 3872  # matches d_model=88, n_heads=4 in the notebook config
    gate = KairosMemoryGate(state_dim=state_dim)
    n_params = sum(p.numel() for p in gate.parameters())
    assert n_params < 200_000, f"memory gate should be a tiny bottleneck, got {n_params} params"


def test_memory_gate_is_shared_across_layers_and_scales():
    model_config = KairosConfig(d_model=32, n_heads=2, n_layers=3, use_memory_gate=True)
    model = KairosDiffusionFM(model_config)
    n_gate_modules = sum(1 for m in model.modules() if type(m).__name__ == "KairosMemoryGate")
    assert n_gate_modules == 1


def test_memory_gate_blends_state_t_with_external_bank(tmp_path):
    from kairos.modeling import KairosMultiCache, gate_memory_bank

    model_config = KairosConfig(d_model=32, n_heads=2, n_layers=2, use_memory_gate=True)
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog"}] * 4
    data_config = DataConfig(text_examples=texts, max_len=32, batch_size=2)
    train_config = TrainConfig(epochs=1, lr=1e-2, save_every=1000, run_dir=str(tmp_path / "run"), max_consecutive_nan=5)
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    layer_idx = pipe.model.backbones[0].deltanet_layer_indices[0]
    head_dim = model_config.hidden_size // model_config.num_attention_heads
    n_heads = model_config.num_attention_heads
    real_shape = (n_heads, head_dim, 2 * head_dim)

    bank = KairosMultiCache(model_config)
    bank.caches[0].ssm_caches[layer_idx] = torch.randn(5, *real_shape, device=pipe.device)

    out = gate_memory_bank(pipe.model, [bank], batch_size=2)
    assert out.caches[0].ssm_caches[layer_idx].shape == (2, *real_shape)

    logs = pipe.train(resume=False, memory_bank=bank)
    assert all(math.isfinite(row["loss"]) for row in logs)


@pytest.mark.slow
def test_training_converges_on_easy_repeated_text(tmp_path, model_config):
    # a small, highly repetitive corpus should converge fast
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog"}] * 8
    data_config = DataConfig(text_examples=texts, max_len=32, batch_size=4)
    train_config = TrainConfig(
        epochs=15, lr=1e-2, save_every=1000, run_dir=str(tmp_path / "run"), max_consecutive_nan=5
    )
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    logs = pipe.train(resume=False)

    assert pipe.skipped_nonfinite_steps == 0
    assert all(math.isfinite(row["loss"]) for row in logs)

    first_epochs_avg = sum(r["loss"] for r in logs if r["epoch"] <= 2) / sum(1 for r in logs if r["epoch"] <= 2)
    last_epochs_avg = sum(r["loss"] for r in logs if r["epoch"] > 13) / sum(1 for r in logs if r["epoch"] > 13)
    assert last_epochs_avg < first_epochs_avg


def test_run_config_dict_contains_train_and_data_params(built_pipeline):
    d = built_pipeline.run_config_dict()
    assert d["train_config"]["lr"] == built_pipeline.train_config.lr
    assert d["data_config"]["batch_size"] == built_pipeline.data_config.batch_size
    assert "model_config" in d


def test_run_config_dict_sanitizes_raw_examples(built_pipeline):
    d = built_pipeline.run_config_dict()
    json.dumps(d)  # must be JSON-serializable, not raise
    value = str(d["data_config"].get("text_examples") or d["data_config"].get("multimodal_examples"))
    assert "omitted" in value or "freed after tokenizing" in value


def test_training_config_json_written_at_build(built_pipeline):
    p = Path(built_pipeline.train_config.run_dir) / "training_config.json"
    assert p.exists()
    d = json.loads(p.read_text())
    assert "train_config" in d and "model_config" in d


def test_checkpoint_embeds_train_config(built_pipeline):
    built_pipeline.train_config.epochs = 1
    built_pipeline.train(resume=False)
    ckpt = built_pipeline.load_checkpoint(str(built_pipeline.ckpt_dir / "best.pt"))
    assert ckpt["train_config"]["lr"] == built_pipeline.train_config.lr


def test_push_to_hub_respects_subfolder(built_pipeline, monkeypatch):
    mock_api = MagicMock()
    monkeypatch.setattr("huggingface_hub.HfApi", lambda: mock_api)

    built_pipeline.push_to_hub("user/repo", subfolder="run-42")

    paths = [c.kwargs.get("path_in_repo") for c in mock_api.upload_folder.call_args_list]
    paths += [c.kwargs.get("path_in_repo") for c in mock_api.upload_file.call_args_list]
    assert "run-42/checkpoints" in paths
    assert "run-42/tensorboard" in paths
    assert "run-42/README.md" in paths
    assert "run-42/training_config.json" in paths


def test_push_to_hub_without_subfolder_uses_repo_root(built_pipeline, monkeypatch):
    mock_api = MagicMock()
    monkeypatch.setattr("huggingface_hub.HfApi", lambda: mock_api)

    built_pipeline.push_to_hub("user/repo")

    paths = [c.kwargs.get("path_in_repo") for c in mock_api.upload_folder.call_args_list]
    paths += [c.kwargs.get("path_in_repo") for c in mock_api.upload_file.call_args_list]
    assert "checkpoints" in paths
    assert "README.md" in paths


def test_model_card_renders_from_template(built_pipeline):
    card = built_pipeline._model_card("user/my-model", "apache-2.0")
    assert "license: apache-2.0" in card
    assert "my-model" in card
    assert "{" not in card.split("```bibtex")[0]  # no leftover unformatted placeholders


def test_build_creates_all_components(built_pipeline):
    assert built_pipeline.model is not None
    assert built_pipeline.dataset is not None
    assert built_pipeline.loader is not None
    assert built_pipeline.optimizer is not None
    assert built_pipeline.scheduler is not None
    assert built_pipeline.hf_trainer is not None


def test_dataset_config_requires_data():
    model_config = KairosConfig(d_model=16, n_heads=2, n_layers=2, num_modalities=8)
    pipe = KairosMultimodalPipeline(model_config, DataConfig(), TrainConfig(run_dir="unused"))
    with pytest.raises(ValueError):
        pipe.build()


def test_train_returns_log_rows(built_pipeline):
    logs = built_pipeline.train()
    assert len(logs) > 0
    assert all("loss" in row and "step" in row and "epoch" in row for row in logs)


def test_train_no_nan_losses(built_pipeline):
    logs = built_pipeline.train()
    assert all(not math.isnan(row["loss"]) for row in logs)


def test_train_epochs_shortcut_uses_target_mask_values_from_step_zero(
    tmp_path, model_config, text_examples, multimodal_examples
):
    """The deprecated `epochs=N` shortcut (diffusion_epochs=N, mae_epochs=transition_epochs=0)
    must keep the pre-curriculum behaviour exactly: mask_p_max/mask_reweight already at their
    target values on the very first step, no MAE/transition stage at all."""
    data_config = DataConfig(
        text_examples=text_examples, multimodal_examples=multimodal_examples, max_len=256, batch_size=2
    )
    train_config = TrainConfig(
        epochs=1, save_every=3, run_dir=str(tmp_path / "run"), mask_p_max=0.7, mask_reweight=True
    )
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()
    pipe.train()
    assert pipe.hf_trainer.mask_p_max == 0.7
    assert pipe.hf_trainer.mask_reweight == 1.0  # continuous blend factor now, not a bool identity


@pytest.mark.slow
def test_train_single_pipeline_moves_through_mae_transition_diffusion_stages(
    tmp_path, model_config, text_examples, multimodal_examples
):
    """One pipeline, one optimizer, one train() call covering all three stages — this replaces
    the old two-pipeline setup (build+train pipe_mae, del it, build a second pipe that resumes
    from its checkpoint)."""
    data_config = DataConfig(
        text_examples=text_examples, multimodal_examples=multimodal_examples, max_len=256, batch_size=2
    )
    train_config = TrainConfig(
        mae_epochs=1,
        transition_epochs=1,
        diffusion_epochs=1,
        save_every=1000,
        run_dir=str(tmp_path / "run"),
        mask_mae_p_max=0.3,
        mask_mae_reweight=False,
        mask_p_max=1.0,
        mask_reweight=True,
    )
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()
    assert pipe.train_config.epochs == 3  # derived total across the three stages

    steps_per_epoch = len(pipe.loader)
    seen_p_max, seen_reweight = [], []

    def _record(step, total, loss_val):
        seen_p_max.append(pipe.hf_trainer.mask_p_max)
        seen_reweight.append(pipe.hf_trainer.mask_reweight)

    pipe.train(progress_callback=_record)

    assert len(seen_p_max) == 3 * steps_per_epoch
    mae_vals = seen_p_max[:steps_per_epoch]
    transition_vals = seen_p_max[steps_per_epoch : 2 * steps_per_epoch]
    diffusion_vals = seen_p_max[2 * steps_per_epoch :]

    # MAE epoch: flat at the MAE ceiling, plain CE
    assert all(v == pytest.approx(0.3) for v in mae_vals)
    assert all(r == pytest.approx(0.0) for r in seen_reweight[:steps_per_epoch])
    # transition epoch: monotonically ramping towards the diffusion target
    assert transition_vals == sorted(transition_vals)
    assert transition_vals[-1] <= 1.0
    # diffusion epoch: flat at the target, full reweighting
    assert all(v == pytest.approx(1.0) for v in diffusion_vals)
    assert all(r == pytest.approx(1.0) for r in seen_reweight[2 * steps_per_epoch :])


def test_train_zero_transition_epochs_jumps_straight_from_mae_to_diffusion(
    tmp_path, model_config, text_examples, multimodal_examples
):
    data_config = DataConfig(
        text_examples=text_examples, multimodal_examples=multimodal_examples, max_len=256, batch_size=2
    )
    train_config = TrainConfig(
        mae_epochs=1,
        transition_epochs=0,
        diffusion_epochs=1,
        save_every=1000,
        run_dir=str(tmp_path / "run"),
        mask_mae_p_max=0.3,
        mask_p_max=1.0,
    )
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()
    steps_per_epoch = len(pipe.loader)
    seen_p_max = []
    pipe.train(progress_callback=lambda step, total, loss: seen_p_max.append(pipe.hf_trainer.mask_p_max))

    assert all(v == pytest.approx(0.3) for v in seen_p_max[:steps_per_epoch])
    assert all(v == pytest.approx(1.0) for v in seen_p_max[steps_per_epoch:])


@pytest.mark.slow
def test_train_resume_mid_curriculum_recovers_correct_stage(tmp_path, model_config, text_examples, multimodal_examples):
    """Resuming from a checkpoint taken mid-curriculum must land in the right stage automatically
    — the stage is a pure function of the persisted global_step, not of which pipeline/stage
    object originally ran it (no separate pipe_mae/pipe objects or manual hand-off anymore)."""
    data_config = DataConfig(
        text_examples=text_examples, multimodal_examples=multimodal_examples, max_len=256, batch_size=2
    )
    train_config = TrainConfig(
        mae_epochs=1,
        transition_epochs=1,
        diffusion_epochs=1,
        save_every=1000,
        last_ckpt_every=1,
        run_dir=str(tmp_path / "run"),
        mask_mae_p_max=0.3,
        mask_p_max=1.0,
    )
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()
    pipe.train()  # runs all 3 stages, checkpointing along the way
    finished_step = pipe.global_step

    fresh_config = TrainConfig(
        mae_epochs=1,
        transition_epochs=1,
        diffusion_epochs=1,
        save_every=1000,
        last_ckpt_every=1,
        run_dir=str(tmp_path / "run"),
        mask_mae_p_max=0.3,
        mask_p_max=1.0,
    )
    fresh_pipe = KairosMultimodalPipeline(model_config, data_config, fresh_config)
    fresh_pipe.build()
    fresh_pipe.train(resume=True)  # nothing left to do, but must not crash / must land at target
    assert fresh_pipe.global_step >= finished_step
    assert fresh_pipe.hf_trainer.mask_p_max == pytest.approx(1.0)


def test_train_produces_checkpoints(built_pipeline):
    built_pipeline.train()
    ckpts = os.listdir(built_pipeline.ckpt_dir)
    assert "best.pt" in ckpts
    assert any(f.startswith("step_") for f in ckpts)


def test_checkpoint_contains_config(built_pipeline):
    built_pipeline.train()
    ckpt = torch.load(built_pipeline.ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    assert "model_state" in ckpt
    assert "config" in ckpt
    assert ckpt["config"]["hidden_size"] == built_pipeline.model_config.hidden_size


def test_load_checkpoint_restores_step(built_pipeline):
    built_pipeline.train()
    step_before = built_pipeline.global_step
    ckpt_path = built_pipeline.ckpt_dir / "best.pt"

    data_config = built_pipeline.data_config
    train_config = built_pipeline.train_config
    fresh = KairosMultimodalPipeline(built_pipeline.model_config, data_config, train_config)
    fresh.build()
    assert fresh.global_step == 0
    ckpt = fresh.load_checkpoint(str(ckpt_path))
    assert fresh.global_step == ckpt["step"]
    assert fresh.global_step <= step_before


def test_per_modality_loss_keys_are_present_modalities(built_pipeline):
    built_pipeline.train()
    per_mod = built_pipeline.check_per_modality_loss(n_batches=10)
    assert set(per_mod.keys()) <= {m.name for m in Modality}
    assert len(per_mod) > 0
    assert all(not math.isnan(v) for v in per_mod.values())


def test_per_modality_loss_before_train_does_not_crash(model_config, text_examples, multimodal_examples, tmp_path):
    data_config = DataConfig(
        text_examples=text_examples, multimodal_examples=multimodal_examples, max_len=256, batch_size=2
    )
    train_config = TrainConfig(epochs=1, run_dir=str(tmp_path / "run2"))
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()
    per_mod = pipe.check_per_modality_loss(n_batches=1)
    assert isinstance(per_mod, dict)


def test_check_per_modality_before_build_raises():
    model_config = KairosConfig(d_model=16, n_heads=2, n_layers=2, num_modalities=8)
    pipe = KairosMultimodalPipeline(
        model_config, DataConfig(text_examples=[{"modality": "text", "text": "hi"}]), TrainConfig(run_dir="unused")
    )
    with pytest.raises(RuntimeError):
        pipe.check_per_modality_loss()


def test_multimodal_path_variant(tmp_path, model_config, multimodal_examples):
    pt_path = tmp_path / "mini.pt"
    torch.save(multimodal_examples, pt_path)
    data_config = DataConfig(multimodal_path=str(pt_path), max_len=256, batch_size=2)
    train_config = TrainConfig(epochs=1, save_every=100, run_dir=str(tmp_path / "run3"))
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()
    logs = pipe.train()
    assert len(logs) > 0


# ------------------------------------------------------------------- summary
def test_summary_without_benchmark(built_pipeline):
    summary = built_pipeline.summary(benchmark=False)
    assert isinstance(summary, TrainingSummary)
    total_params, _ = count_parameters(built_pipeline.model)
    assert summary.total_params == total_params
    assert summary.steps_per_epoch == len(built_pipeline.loader)
    assert summary.total_steps == built_pipeline.train_config.epochs * len(built_pipeline.loader)
    assert summary.avg_step_time_sec is None
    assert summary.estimated_total_time_sec is None


def test_summary_with_benchmark_estimates_time(built_pipeline):
    summary = built_pipeline.summary(benchmark=True, n_bench_steps=1)
    assert summary.avg_step_time_sec is not None
    assert summary.avg_step_time_sec > 0
    assert summary.estimated_total_time_sec == pytest.approx(summary.avg_step_time_sec * summary.total_steps)


def test_summary_reports_current_compute_backends(built_pipeline):
    import kairos.pipeline as pipeline_mod

    summary = built_pipeline.summary(benchmark=False)

    assert summary.attn_impl == pipeline_mod._ATTN_IMPL
    assert summary.delta_rule_backend == pipeline_mod._DELTA_RULE_BACKEND
    assert summary.causal_conv1d_backend == pipeline_mod._CAUSAL_CONV1D_BACKEND
    assert "Compute backends" in str(summary)


def test_summary_active_params_equals_total_when_dense(built_pipeline):
    summary = built_pipeline.summary(benchmark=False)
    assert built_pipeline.model_config.use_moe is False
    assert summary.active_params == summary.total_params


def test_summary_active_params_less_than_total_when_moe(tmp_path, text_examples):
    model_config = KairosConfig(
        d_model=32,
        n_heads=4,
        n_layers=2,
        num_modalities=8,
        attnres_block_size=2,
        use_moe=True,
        n_routed_experts=4,
        num_local_experts=4,
        num_experts_per_tok=1,
        n_shared_experts=1,
    )
    data_config = DataConfig(text_examples=text_examples, max_len=256, batch_size=2)
    train_config = TrainConfig(epochs=1, run_dir=str(tmp_path / "run"))
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    summary = pipe.summary(benchmark=False)
    assert summary.active_params < summary.total_params


def test_summary_benchmark_does_not_change_model_or_optimizer_state(built_pipeline):
    before_model = {k: v.clone() for k, v in built_pipeline.model.state_dict().items()}
    before_optim = copy.deepcopy(built_pipeline.optimizer.state_dict())

    built_pipeline.summary(benchmark=True, n_bench_steps=2)

    after_model = built_pipeline.model.state_dict()
    for key, val in before_model.items():
        assert torch.equal(val, after_model[key]), f"param {key} changed after summary(benchmark=True)"

    after_optim = built_pipeline.optimizer.state_dict()
    assert list(before_optim["state"].keys()) == list(after_optim["state"].keys())


def test_summary_benchmark_does_not_advance_global_step(built_pipeline):
    step_before = built_pipeline.global_step
    built_pipeline.summary(benchmark=True, n_bench_steps=2)
    assert built_pipeline.global_step == step_before


def test_summary_before_build_raises():
    model_config = KairosConfig(d_model=16, n_heads=2, n_layers=2, num_modalities=8)
    pipe = KairosMultimodalPipeline(
        model_config, DataConfig(text_examples=[{"modality": "text", "text": "hi"}]), TrainConfig(run_dir="unused")
    )
    with pytest.raises(RuntimeError):
        pipe.summary()


# ------------------------------------------------------------- memory_report / summary fusion
def test_memory_report_returns_detailed_measured_report(built_pipeline):
    from kairos.utils import DetailedMemoryReport

    report = built_pipeline.memory_report()

    assert isinstance(report, DetailedMemoryReport)
    assert report.unique_param_bytes > 0
    assert report.grad_bytes > 0
    assert report.optimizer_state_bytes > 0
    assert report.rss_before_mb >= 0
    assert report.rss_after_optimizer_step_mb >= 0


def test_memory_report_restores_model_and_optimizer_state(built_pipeline):
    before_model = {k: v.clone() for k, v in built_pipeline.model.state_dict().items()}
    before_optim = copy.deepcopy(built_pipeline.optimizer.state_dict())

    built_pipeline.memory_report()

    after_model = built_pipeline.model.state_dict()
    for key, val in before_model.items():
        assert torch.equal(val, after_model[key]), f"param {key} changed after memory_report()"
    after_optim = built_pipeline.optimizer.state_dict()
    assert list(before_optim["state"].keys()) == list(after_optim["state"].keys())


def test_memory_report_does_not_advance_global_step(built_pipeline):
    step_before = built_pipeline.global_step
    built_pipeline.memory_report()
    assert built_pipeline.global_step == step_before


def test_memory_report_before_build_raises():
    model_config = KairosConfig(d_model=16, n_heads=2, n_layers=2, num_modalities=8)
    pipe = KairosMultimodalPipeline(
        model_config, DataConfig(text_examples=[{"modality": "text", "text": "hi"}]), TrainConfig(run_dir="unused")
    )
    with pytest.raises(RuntimeError):
        pipe.memory_report()


def test_profile_returns_module_time_report(built_pipeline):
    from kairos.utils import ModuleTimeReport

    report = built_pipeline.profile(n_steps=2)

    assert isinstance(report, ModuleTimeReport)
    assert report.step_ms > 0
    assert len(report.rows) > 0
    assert all(r["self_ms"] >= 0 and r["calls"] >= 1 for r in report.rows)


def test_profile_restores_model_and_optimizer_state(built_pipeline):
    before_model = {k: v.clone() for k, v in built_pipeline.model.state_dict().items()}
    before_optim = copy.deepcopy(built_pipeline.optimizer.state_dict())

    built_pipeline.profile(n_steps=2)

    after_model = built_pipeline.model.state_dict()
    for key, val in before_model.items():
        assert torch.equal(val, after_model[key]), f"param {key} changed after profile()"
    after_optim = built_pipeline.optimizer.state_dict()
    assert list(before_optim["state"].keys()) == list(after_optim["state"].keys())


def test_profile_does_not_advance_global_step(built_pipeline):
    step_before = built_pipeline.global_step
    built_pipeline.profile(n_steps=2)
    assert built_pipeline.global_step == step_before


def test_profile_before_build_raises():
    model_config = KairosConfig(d_model=16, n_heads=2, n_layers=2, num_modalities=8)
    pipe = KairosMultimodalPipeline(
        model_config, DataConfig(text_examples=[{"modality": "text", "text": "hi"}]), TrainConfig(run_dir="unused")
    )
    with pytest.raises(RuntimeError):
        pipe.profile()


def test_summary_benchmark_uses_measured_memory_matching_memory_report(built_pipeline):
    """summary(benchmark=True) should fold in the same kind of real measurement as
    memory_report() (regression test for the old behaviour: two separate deepcopy'd runs
    with estimate-only memory numbers in summary())."""
    summary = built_pipeline.summary(benchmark=True, n_bench_steps=1)

    assert summary.measured_memory is True
    assert summary.param_memory_mb > 0
    assert summary.optimizer_memory_mb > 0
    # sanity: optimizer memory scales with trainable params (state is fp32 regardless of dtype)
    assert summary.optimizer_memory_mb > 0.5 * summary.param_memory_mb


def test_summary_uses_generous_warmup_when_compiled(built_pipeline, monkeypatch):
    """A single warmup step only compiles one bucket size; varied batches need more."""
    monkeypatch.setattr(built_pipeline, "compiled", True)
    seen_kwargs = {}
    real_benchmark_step_time = pipeline_module.benchmark_step_time

    def _spy_benchmark_step_time(step_fn, **kwargs):
        seen_kwargs.update(kwargs)
        return real_benchmark_step_time(step_fn, **kwargs)

    monkeypatch.setattr(pipeline_module, "benchmark_step_time", _spy_benchmark_step_time)

    built_pipeline.summary(benchmark=True, n_bench_steps=3)

    assert seen_kwargs["warmup"] >= 10


def test_summary_skips_warmup_when_not_compiled(built_pipeline, monkeypatch):
    seen_kwargs = {}
    real_benchmark_step_time = pipeline_module.benchmark_step_time

    def _spy_benchmark_step_time(step_fn, **kwargs):
        seen_kwargs.update(kwargs)
        return real_benchmark_step_time(step_fn, **kwargs)

    monkeypatch.setattr(pipeline_module, "benchmark_step_time", _spy_benchmark_step_time)

    built_pipeline.summary(benchmark=True, n_bench_steps=3)

    assert seen_kwargs["warmup"] == 0


def test_summary_memory_measurement_uses_uncompiled_model_timing_uses_model_forward(built_pipeline, monkeypatch):
    """Memory pass uses compute_loss(self.model, ...); timed steps use self.model_forward."""

    class _Proxy(torch.nn.Module):
        def __init__(self, wrapped):
            super().__init__()
            self.wrapped = wrapped

        def forward(self, *args, **kwargs):
            return self.wrapped(*args, **kwargs)

        def __getattr__(self, name):
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.wrapped, name)

    proxy = _Proxy(built_pipeline.model)
    monkeypatch.setattr(built_pipeline, "model_forward", proxy)
    seen_models = []
    real_compute_loss = built_pipeline.hf_trainer.compute_loss

    def _spy_compute_loss(model, *args, **kwargs):
        seen_models.append(model)
        return real_compute_loss(model, *args, **kwargs)

    monkeypatch.setattr(built_pipeline.hf_trainer, "compute_loss", _spy_compute_loss)

    built_pipeline.summary(benchmark=True, n_bench_steps=1)

    assert seen_models[0] is built_pipeline.model
    assert seen_models[1] is proxy


def test_summary_str_shows_measured_label_when_benchmarked(built_pipeline):
    summary = built_pipeline.summary(benchmark=True, n_bench_steps=1)
    text = str(summary)
    assert "Measured model memory:" in text
    assert "Measured optimizer mem:" in text
    assert "Measured total memory:" in text


def test_summary_str_shows_est_label_without_benchmark(built_pipeline):
    summary = built_pipeline.summary(benchmark=False)
    text = str(summary)
    assert "Est. model memory:" in text
    assert summary.measured_memory is False


def test_summary_n_bench_steps_one_still_produces_avg_step_time(built_pipeline):
    """Regression test: the single benchmarked step must still count towards the timing budget."""
    summary = built_pipeline.summary(benchmark=True, n_bench_steps=1)
    assert summary.avg_step_time_sec is not None
    assert summary.avg_step_time_sec > 0
    assert summary.estimated_total_time_sec is not None


def test_summary_scales_steps_by_visible_gpus_when_train_would_auto_launch_ddp(built_pipeline, monkeypatch):
    """summary() must mirror train()'s DDP step split, not the full single-GPU dataset."""
    single_gpu_summary = built_pipeline.summary(benchmark=False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)

    multi_gpu_summary = built_pipeline.summary(benchmark=False)

    assert multi_gpu_summary.n_gpus == 4
    assert multi_gpu_summary.steps_per_epoch == math.ceil(single_gpu_summary.steps_per_epoch / 4)
    assert multi_gpu_summary.total_steps == multi_gpu_summary.epochs * multi_gpu_summary.steps_per_epoch


def test_summary_does_not_scale_steps_when_already_distributed(built_pipeline, monkeypatch):
    """A DDP rank (self.distributed=True) must not have summary() divide its steps again."""
    monkeypatch.setattr(built_pipeline, "distributed", True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)

    summary = built_pipeline.summary(benchmark=False)

    assert summary.n_gpus == 1
    assert summary.steps_per_epoch == len(built_pipeline.loader)


def test_summary_ddp_benchmark_true_routes_through_ddp_when_multi_gpu_visible(built_pipeline, monkeypatch):
    """ddp_benchmark=True is the opt-in for a real multi-GPU torchrun benchmark, not the default."""
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    fake_summary = TrainingSummary(
        total_params=1,
        trainable_params=1,
        active_params=1,
        param_memory_mb=0.0,
        optimizer_memory_mb=0.0,
        total_memory_mb=0.0,
        steps_per_epoch=1,
        epochs=1,
        total_steps=1,
    )
    calls = []

    def _fake_run_via_ddp(action, **kwargs):
        calls.append((action, kwargs))
        return {"summary": fake_summary}

    monkeypatch.setattr(built_pipeline, "_run_via_ddp", _fake_run_via_ddp)

    result = built_pipeline.summary(benchmark=True, n_bench_steps=3, ddp_benchmark=True)

    assert result is fake_summary
    expected_kwargs = {"benchmark": True, "n_bench_steps": 3}
    assert calls == [("summary", {"resume": False, "action_kwargs": expected_kwargs})]


def test_train_auto_launch_passes_phase_callback_to_run_via_ddp(built_pipeline, monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    calls = []

    def _fake_run_via_ddp(action, **kwargs):
        calls.append((action, kwargs))
        return {"log_rows": ["fake_row"]}

    monkeypatch.setattr(built_pipeline, "_run_via_ddp", _fake_run_via_ddp)
    _phase_cb = lambda name: None

    logs = built_pipeline.train(phase_callback=_phase_cb, resume=False)

    assert calls[0][0] == "train"
    assert calls[0][1]["phase_callback"] is _phase_cb
    assert logs == ["fake_row"]


def test_replay_ddp_log_forwards_step_and_phase_lines(tmp_path):
    log_path = tmp_path / "train_ddp.log"
    log_path.write_text("phase build\nstep 1/5  loss 0.5000\nsome noise\nphase run\nstep 2/5  loss 0.4000\n")
    steps, phases = [], []

    index = KairosMultimodalPipeline._replay_ddp_log(
        log_path, 0, lambda s, t, ell: steps.append((s, t, ell)), phases.append
    )

    assert steps == [(1, 5, 0.5), (2, 5, 0.4)]
    assert phases == ["build", "run"]
    assert index == 5


def test_replay_ddp_log_survives_a_broken_progress_callback(tmp_path):
    log_path = tmp_path / "train_ddp.log"
    log_path.write_text("step 1/2  loss 0.5000\nstep 2/2  loss 0.4000\n")

    def _broken_callback(step, total, loss_val):
        raise RuntimeError("UI widget crashed")

    index = KairosMultimodalPipeline._replay_ddp_log(log_path, 0, _broken_callback)

    assert index == 2  # both lines still consumed despite the callback raising every time


def test_replay_ddp_log_survives_a_broken_phase_callback(tmp_path):
    log_path = tmp_path / "train_ddp.log"
    log_path.write_text("phase build\nphase run\n")

    def _broken_phase(name):
        raise RuntimeError("UI widget crashed")

    index = KairosMultimodalPipeline._replay_ddp_log(log_path, 0, None, _broken_phase)

    assert index == 2


def test_replay_ddp_log_relays_real_triton_autotuning_lines_as_phases(tmp_path):
    log_path = tmp_path / "train_ddp.log"
    log_path.write_text(
        "phase run\nAutotuning kernel l2norm_fwd_kernel with config BT: 8, num_warps: 1\nfinished after 6.31s,\n"
    )
    phases = []

    KairosMultimodalPipeline._replay_ddp_log(log_path, 0, None, phases.append)

    assert phases == ["run", "autotuning l2norm_fwd_kernel", "finished after 6.31s,"]


def test_replay_ddp_log_ignores_phase_lines_without_phase_callback(tmp_path):
    log_path = tmp_path / "train_ddp.log"
    log_path.write_text("phase build\nstep 1/2  loss 0.1000\n")
    steps = []

    index = KairosMultimodalPipeline._replay_ddp_log(log_path, 0, lambda s, t, ell: steps.append((s, t, ell)))

    assert steps == [(1, 2, 0.1)]
    assert index == 2


def test_heartbeat_due_after_interval_elapsed():
    assert KairosMultimodalPipeline._heartbeat_due(now=20.0, last_activity=0.0, interval=15) is True


def test_heartbeat_not_due_before_interval_elapsed():
    assert KairosMultimodalPipeline._heartbeat_due(now=10.0, last_activity=0.0, interval=15) is False


def test_run_via_ddp_emits_heartbeat_when_log_stays_quiet(tmp_path, built_pipeline, monkeypatch):
    monkeypatch.setattr(built_pipeline.train_config, "run_dir", str(tmp_path))
    poll_results = iter([None, None, 0])

    class _FakeProc:
        returncode = 0

        def poll(self):
            return next(poll_results, 0)

    monkeypatch.setattr(pipeline_module, "launch_ddp", lambda *a, **kw: _FakeProc())
    monkeypatch.setattr(built_pipeline, "_load_ddp_results", lambda run_dir: {"log_rows": []})
    monkeypatch.setattr(pipeline_module.time, "sleep", lambda s: None)
    clock = iter([0.0, 1.0, 30.0])
    monkeypatch.setattr(pipeline_module.time, "monotonic", lambda: next(clock, 30.0))
    phases = []

    built_pipeline._run_via_ddp("train", phase_callback=phases.append, resume=False)

    assert any("still working" in p for p in phases)


def test_summary_default_does_not_launch_ddp_and_warns_with_multi_gpu(built_pipeline, monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(built_pipeline, "_run_via_ddp", MagicMock(side_effect=AssertionError("must not be called")))

    with pytest.warns(UserWarning, match="cuda:0"):
        summary = built_pipeline.summary(benchmark=True, n_bench_steps=1)

    assert summary.avg_step_time_sec is not None
    assert summary.single_gpu_benchmark is True


def test_summary_does_not_flag_single_gpu_benchmark_on_one_visible_gpu(built_pipeline):
    summary = built_pipeline.summary(benchmark=True, n_bench_steps=1)

    assert summary.single_gpu_benchmark is False


def test_summary_benchmark_false_does_not_launch_ddp_even_with_multi_gpu(built_pipeline, monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(built_pipeline, "_run_via_ddp", MagicMock(side_effect=AssertionError("must not be called")))

    summary = built_pipeline.summary(benchmark=False)

    assert summary.n_gpus == 4


def test_summary_benchmark_does_not_relaunch_ddp_when_already_distributed(built_pipeline, monkeypatch):
    """A rank inside an already-launched DDP job must never spawn another torchrun subprocess."""
    monkeypatch.setattr(built_pipeline, "distributed", True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(built_pipeline, "_run_via_ddp", MagicMock(side_effect=AssertionError("must not relaunch")))

    summary = built_pipeline.summary(benchmark=True, n_bench_steps=1, ddp_benchmark=True)

    assert summary.avg_step_time_sec is not None


def test_build_never_constructs_data_parallel(built_pipeline):
    # regression: DataParallel is fully removed -- model_forward must never be that type
    assert not isinstance(built_pipeline.model_forward, torch.nn.DataParallel)


def test_build_warns_and_uses_single_gpu_when_multiple_visible_without_torchrun(
    tmp_path, model_config, text_examples, monkeypatch
):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    pipe = _unbuilt_pipe(tmp_path, model_config, text_examples)

    with pytest.warns(UserWarning, match="Multiple GPUs visible"):
        pipe.build()

    assert not isinstance(pipe.model_forward, torch.nn.DataParallel)


def test_build_does_not_warn_with_a_single_gpu(tmp_path, model_config, text_examples, recwarn):
    pipe = _unbuilt_pipe(tmp_path, model_config, text_examples)
    pipe.build()
    assert not any("Multiple GPUs visible" in str(w.message) for w in recwarn)


def test_summary_benchmark_handles_exhausted_loader_gracefully(built_pipeline, monkeypatch):
    """If the loader yields nothing at all (edge case: e.g. an empty split), summary(benchmark=
    True) must not crash — it should fall back to no timing/no measured memory instead of
    raising StopIteration."""
    monkeypatch.setattr(built_pipeline, "loader", [])

    summary = built_pipeline.summary(benchmark=True, n_bench_steps=2)

    assert summary.avg_step_time_sec is None
    assert summary.estimated_total_time_sec is None
    assert summary.measured_memory is False


# -------------------------------------------------------------- async checkpoints
def test_save_defaults_to_synchronous_write(built_pipeline, tmp_path):
    path = tmp_path / "sync.pt"
    built_pipeline._save(path, loss_val=0.5, epoch=1)
    assert path.exists()  # wait=True (default): file must exist the instant _save() returns


def test_save_async_write_completes_after_flush(built_pipeline, tmp_path):
    path = tmp_path / "async.pt"
    built_pipeline._save(path, loss_val=0.5, epoch=1, wait=False)

    built_pipeline._flush_checkpoint_writes()

    assert path.exists()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    assert ckpt["loss"] == 0.5


def test_async_save_does_not_block_caller(built_pipeline, tmp_path, monkeypatch):
    """Regression test: wait=False must return while the write is still parked (no wall-clock)."""
    import threading

    release = threading.Event()
    real_save = torch.save

    def _parked_save(payload, path):
        release.wait(timeout=30)
        real_save(payload, path)

    monkeypatch.setattr(torch, "save", _parked_save)
    path = tmp_path / "slow.pt"

    built_pipeline._save(path, loss_val=0.5, epoch=1, wait=False)

    assert not path.exists()  # returned before the writer thread could finish
    release.set()
    built_pipeline._flush_checkpoint_writes()
    assert path.exists()


def test_flush_checkpoint_writes_reraises_background_failure(built_pipeline, tmp_path, monkeypatch):
    def _broken_save(payload, path):
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", _broken_save)

    built_pipeline._save(tmp_path / "broken.pt", loss_val=0.5, epoch=1, wait=False)

    with pytest.raises(OSError, match="disk full"):
        built_pipeline._flush_checkpoint_writes()


@pytest.mark.slow
def test_train_flushes_pending_checkpoint_before_hub_push(tmp_path, model_config, text_examples, monkeypatch):
    """train() must flush the async last.pt write before the hub push reads it."""
    monkeypatch.setattr("huggingface_hub.HfApi.create_repo", lambda self, repo_id, **kw: None)
    uploaded_bytes = {}

    def _fake_upload(self, path_or_fileobj, path_in_repo, repo_id):
        uploaded_bytes[path_in_repo] = Path(path_or_fileobj).read_bytes()

    monkeypatch.setattr("huggingface_hub.HfApi.upload_file", _fake_upload)

    data_config = DataConfig(text_examples=text_examples, max_len=256, batch_size=2)
    train_config = TrainConfig(
        epochs=1,
        save_every=1,
        last_ckpt_every=1,
        run_dir=str(tmp_path / "run"),
        hub_repo_id="me/kairos-test",
        hub_push_every_ckpt=True,
    )
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()
    pipe.train()

    assert any(b for name, b in uploaded_bytes.items() if name.endswith("last.pt"))


def test_train_flushes_last_ckpt_writes_before_finishing(built_pipeline):
    """Regression test: train() must flush pending async writes at completion, not race the final save."""
    built_pipeline.train()

    assert (built_pipeline.ckpt_dir / "last.pt").exists()  # kept on disk even after a clean finish
    assert built_pipeline._pending_ckpt_futures == []


def test_last_ckpt_saves_are_async_but_still_readable_after_train(built_pipeline):
    logs = built_pipeline.train()
    assert len(logs) > 0
    # every pending background write must be drained by train()'s own finally block
    assert built_pipeline._pending_ckpt_futures == []


# --------------------------------------------------------------------- hub
def test_build_creates_hub_repo_when_configured(tmp_path, model_config, text_examples, monkeypatch):
    calls = []
    monkeypatch.setattr("huggingface_hub.HfApi.create_repo", lambda self, repo_id, **kw: calls.append((repo_id, kw)))

    data_config = DataConfig(text_examples=text_examples, max_len=256, batch_size=2)
    train_config = TrainConfig(
        epochs=1, run_dir=str(tmp_path / "run"), hub_repo_id="me/kairos-test", hub_push_every_ckpt=True
    )
    KairosMultimodalPipeline(model_config, data_config, train_config).build()

    assert calls == [("me/kairos-test", {"private": False, "exist_ok": True})]


@pytest.mark.slow
def test_train_pushes_checkpoints_to_hub_at_save_every(tmp_path, model_config, text_examples, monkeypatch):
    monkeypatch.setattr("huggingface_hub.HfApi.create_repo", lambda self, repo_id, **kw: None)
    pushed = []
    monkeypatch.setattr(
        "huggingface_hub.HfApi.upload_file",
        lambda self, path_or_fileobj, path_in_repo, repo_id: pushed.append(path_in_repo),
    )

    data_config = DataConfig(text_examples=text_examples, max_len=256, batch_size=2)
    train_config = TrainConfig(
        epochs=1, save_every=1, run_dir=str(tmp_path / "run"), hub_repo_id="me/kairos-test", hub_push_every_ckpt=True
    )
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()
    pipe.train()

    assert any(p.endswith("last.pt") for p in pushed)
    assert any("step_" in p for p in pushed)


@pytest.mark.slow
def test_train_does_not_push_when_hub_push_disabled(built_pipeline, monkeypatch):
    pushed = []
    monkeypatch.setattr("huggingface_hub.HfApi.upload_file", lambda self, **kw: pushed.append(kw))
    built_pipeline.train_config.hub_repo_id = "me/kairos-test"  # set but hub_push_every_ckpt stays False
    built_pipeline.train()
    assert pushed == []


def test_load_checkpoint_from_hub_downloads_then_loads(built_pipeline, monkeypatch, tmp_path):
    ckpt_path = tmp_path / "last.pt"
    built_pipeline._save(ckpt_path, loss_val=0.5, epoch=1)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda repo_id, filename: str(ckpt_path))

    step_before_save = built_pipeline.global_step
    built_pipeline.global_step = -1  # force a visible change so
    ckpt = built_pipeline.load_checkpoint_from_hub("me/kairos-test")

    assert ckpt["step"] == step_before_save
    assert built_pipeline.global_step == step_before_save


def test_train_resumes_from_hub_when_no_local_checkpoint(tmp_path, model_config, text_examples, monkeypatch):
    # simulate a previous run's checkpoint on the hub
    donor_config = DataConfig(text_examples=text_examples, max_len=256, batch_size=2)
    donor = KairosMultimodalPipeline(model_config, donor_config, TrainConfig(epochs=1, run_dir=str(tmp_path / "donor")))
    donor.build()
    hub_ckpt_path = tmp_path / "hub_last.pt"
    donor.global_step = 999
    donor._save(hub_ckpt_path, loss_val=0.1, epoch=2)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda repo_id, filename: str(hub_ckpt_path))

    data_config = DataConfig(text_examples=text_examples, max_len=256, batch_size=2)
    train_config = TrainConfig(epochs=2, run_dir=str(tmp_path / "run"), hub_repo_id="me/kairos-test")
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()
    pipe.train(resume=True)

    assert pipe.global_step > 999  # started counting up from the


def test_train_starts_fresh_when_hub_has_no_checkpoint(built_pipeline, monkeypatch):
    def _raise(repo_id, filename):
        raise Exception("404")  # noqa: TRY002 — mirrors a real hf_hub_download failure

    monkeypatch.setattr("huggingface_hub.hf_hub_download", _raise)
    built_pipeline.train_config.hub_repo_id = "me/kairos-test"
    logs = built_pipeline.train(resume=True)
    assert len(logs) > 0


def test_train_starts_fresh_when_local_checkpoint_is_incompatible(tmp_path, text_examples):
    # warn and start fresh
    old_config = KairosConfig(d_model=32, n_heads=4, n_layers=6, num_modalities=8, attnres_block_size=2)
    data_config = DataConfig(text_examples=text_examples, max_len=256, batch_size=2)
    old_pipe = KairosMultimodalPipeline(old_config, data_config, TrainConfig(epochs=1, run_dir=str(tmp_path / "old")))
    old_pipe.build()
    old_pipe.global_step = 999
    old_pipe._save(old_pipe.ckpt_dir / "last.pt", loss_val=0.1, epoch=2)

    new_config = KairosConfig(d_model=32, n_heads=4, n_layers=3, num_modalities=8, attnres_block_size=2)
    new_pipe = KairosMultimodalPipeline(new_config, data_config, TrainConfig(epochs=1, run_dir=str(tmp_path / "old")))
    new_pipe.build()  # same run_dir -> sees the

    with pytest.warns(UserWarning, match="incompatible"):
        logs = new_pipe.train(resume=True)

    assert len(logs) > 0
    assert new_pipe.global_step != 999  # did not pick up the


def test_train_calls_compute_loss_with_model_forward_not_bare_model(built_pipeline, monkeypatch):
    """Regression: train() must call compute_loss(self.model_forward, ...), not the bare model."""

    # distinct proxy identity, so we can prove train() calls model_forward and not self.model
    class _Proxy(torch.nn.Module):
        def __init__(self, wrapped):
            super().__init__()
            self.wrapped = wrapped

        def forward(self, *args, **kwargs):
            return self.wrapped(*args, **kwargs)

        def __getattr__(self, name):
            # fall back to the wrapped model so `model.lm_head` etc. still resolve
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.wrapped, name)

    proxy = _Proxy(built_pipeline.model)
    built_pipeline.model_forward = proxy

    real_compute_loss = built_pipeline.hf_trainer.compute_loss
    seen_models = []

    def _spy_compute_loss(model, batch, **kw):
        seen_models.append(model)
        return real_compute_loss(model, batch, **kw)

    monkeypatch.setattr(built_pipeline.hf_trainer, "compute_loss", _spy_compute_loss)
    built_pipeline.train(resume=False)

    assert seen_models  # at least one training step ran
    assert all(m is built_pipeline.model_forward for m in seen_models)


def test_nan_batch_resets_memory_gate_cache_instead_of_propagating(tmp_path, text_examples, monkeypatch):
    """A poisoned recurrent state must be dropped on a non-finite loss, not fed to the next batch."""
    cfg = KairosConfig(
        d_model=32, n_heads=4, n_layers=4, num_modalities=8, attnres_block_size=2, intermediate_size=64,
        use_memory_gate=True,
    )
    data_config = DataConfig(text_examples=text_examples, max_len=64, batch_size=1)
    train_config = TrainConfig(epochs=1, save_every=100, run_dir=str(tmp_path / "run"), max_consecutive_nan=3)
    pipe = KairosMultimodalPipeline(cfg, data_config, train_config)
    pipe.build()

    real_multi_cache = pipeline_module.KairosMultiCache
    caches_created = []

    def _poison_first_cache(config):
        cache = real_multi_cache(config)
        caches_created.append(cache)
        if len(caches_created) == 1:  # a NaN lands in the recurrent state on the first batch
            for c in cache.caches:
                c.ssm_caches[0] = torch.full((1, 1), float("nan"))
        return cache

    real_compute_loss = pipe.hf_trainer.compute_loss
    calls = {"n": 0}

    def _compute_loss(model, batch, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return torch.tensor(float("nan"), requires_grad=True)
        return real_compute_loss(model, batch, **kw)

    monkeypatch.setattr(pipeline_module, "KairosMultiCache", _poison_first_cache)
    monkeypatch.setattr(pipe.hf_trainer, "compute_loss", _compute_loss)

    with pytest.warns(UserWarning, match="non-finite"):
        logs = pipe.train(resume=False)

    assert pipe.skipped_nonfinite_steps == 1
    assert all(math.isfinite(row["loss"]) for row in logs)
    assert pipe.nan_log[0]["cache_nonfinite"] is True
    assert len(caches_created) >= 2 and cache_is_finite(caches_created[1])


def test_memory_gate_does_not_amplify_recurrent_state():
    """The gate must be contractive across batches: a gain > 1 makes the cache explode to NaN."""
    from kairos.modeling import KairosDiffusionFM, KairosMultiCache, gate_memory_bank

    cfg = KairosConfig(d_model=32, n_heads=2, n_layers=2, use_memory_gate=True)
    model = KairosDiffusionFM(cfg)
    bank = KairosMultiCache(cfg)
    layer = model.backbones[0].deltanet_layer_indices[0]
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    real_shape = (cfg.num_attention_heads, head_dim, 2 * head_dim)
    bank.caches[0].ssm_caches[layer] = torch.full((2, *real_shape), 25.0)
    bank.caches[0].ssm_caches[layer][0, 0, 0, 0] = 1000.0  # a large state must stay bounded

    state = bank
    for _ in range(6):
        state = gate_memory_bank(model, [state], batch_size=2)
        assert torch.isfinite(state.caches[0].ssm_caches[layer]).all()
        assert float(state.caches[0].ssm_caches[layer].detach().abs().max()) <= 1000.0


def test_memory_gate_is_convex_and_non_expansive():
    """Even with the learned gate saturated, the state must stay inside the convex hull of its inputs."""
    from kairos.modeling import KairosMemoryGate

    state_dim = 16
    gate = KairosMemoryGate(state_dim=state_dim)
    with torch.no_grad():
        gate.gate_logit.fill_(20.0)  # sigmoid ~ 1: no damping from the blend gate
    state_t = torch.randn(3, state_dim) * 100.0
    memory = torch.randn(4, state_dim) * 50.0
    out = gate(state_t, memory)
    bound = max(float(state_t.abs().max()), float(memory.abs().max()))
    assert torch.isfinite(out).all()
    assert out.detach().abs().max().item() <= bound + 1e-5
    assert out.dtype == state_t.dtype


def test_optimizer_step_skips_nonfinite_gradients(built_pipeline, monkeypatch):
    """A NaN gradient must not be applied to the weights."""
    before = {n: p.detach().clone() for n, p in built_pipeline.model.named_parameters()}
    first_param = next(iter(built_pipeline.model.parameters()))
    loss = first_param.sum() * 0.0
    real_backward = torch.Tensor.backward

    def _poison_backward(tensor, *args, **kwargs):
        real_backward(tensor, *args, **kwargs)
        first_param.grad.fill_(float("nan"))

    monkeypatch.setattr(torch.Tensor, "backward", _poison_backward)
    assert built_pipeline._optimizer_step(loss, built_pipeline.optimizer, built_pipeline.scheduler) is False
    for name, param in built_pipeline.model.named_parameters():
        assert torch.equal(param.detach(), before[name])


def test_train_skips_nonfinite_loss_batches(built_pipeline, monkeypatch):
    real_compute_loss = built_pipeline.hf_trainer.compute_loss
    calls = {"n": 0}

    def _flaky_compute_loss(model, batch, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return torch.tensor(float("nan"), requires_grad=True)
        return real_compute_loss(model, batch, **kw)

    monkeypatch.setattr(built_pipeline.hf_trainer, "compute_loss", _flaky_compute_loss)

    with pytest.warns(UserWarning, match="non-finite"):
        logs = built_pipeline.train(resume=False)

    assert built_pipeline.skipped_nonfinite_steps == 1
    assert all(math.isfinite(row["loss"]) for row in logs)  # the nan batch never made


def test_nan_log_captures_diagnostics(built_pipeline, monkeypatch):
    def _always_nan(model, batch, **kw):
        return torch.tensor(float("nan"), requires_grad=True)

    monkeypatch.setattr(built_pipeline.hf_trainer, "compute_loss", _always_nan)
    built_pipeline.train_config.max_consecutive_nan = 1000  # don't trip the circuit breaker

    with pytest.warns(UserWarning, match="non-finite"):
        built_pipeline.train(resume=False)

    assert len(built_pipeline.nan_log) == built_pipeline.skipped_nonfinite_steps
    assert all("step" in row and "loss" in row for row in built_pipeline.nan_log)


def test_nan_log_includes_trainer_diagnostics_for_real_forward_pass(built_pipeline, monkeypatch):
    # don't mock compute_loss: make forward emit NaN so the real check fires
    real_forward = built_pipeline.model.forward

    def _nan_forward(*args, **kw):
        out = real_forward(*args, **kw)
        out.logits[:] = float("nan")
        return out

    monkeypatch.setattr(built_pipeline.model, "forward", _nan_forward)
    built_pipeline.train_config.max_consecutive_nan = 1000

    with pytest.warns(UserWarning, match="non-finite"):
        built_pipeline.train(resume=False)

    assert built_pipeline.nan_log
    row = built_pipeline.nan_log[0]
    assert "logits_nan_frac" in row
    assert "batch_size" in row


def test_training_aborts_after_too_many_consecutive_nans(built_pipeline, monkeypatch):
    def _always_nan(model, batch, **kw):
        return torch.tensor(float("nan"), requires_grad=True)

    monkeypatch.setattr(built_pipeline.hf_trainer, "compute_loss", _always_nan)
    built_pipeline.train_config.max_consecutive_nan = 3

    with pytest.warns(UserWarning, match="non-finite"), pytest.raises(RuntimeError, match="consecutive non-finite"):
        built_pipeline.train(resume=False)

    # circuit breaker must fire at the configured limit
    assert built_pipeline.skipped_nonfinite_steps == 3


def test_consecutive_nan_counter_resets_on_a_good_batch(built_pipeline, monkeypatch):
    real_compute_loss = built_pipeline.hf_trainer.compute_loss
    calls = {"n": 0}

    def _nan_every_other(model, batch, **kw):
        calls["n"] += 1
        if calls["n"] % 2 == 1:
            return torch.tensor(float("nan"), requires_grad=True)
        return real_compute_loss(model, batch, **kw)

    monkeypatch.setattr(built_pipeline.hf_trainer, "compute_loss", _nan_every_other)
    built_pipeline.train_config.max_consecutive_nan = 2  # would trip if the counter

    with pytest.warns(UserWarning, match="non-finite"):
        built_pipeline.train(resume=False)  # should complete without raising


def test_circuit_breaker_error_includes_nan_source(built_pipeline, monkeypatch):
    real_forward = built_pipeline.model.forward

    def _nan_forward(*args, **kw):
        out = real_forward(*args, **kw)
        out.logits[:] = float("nan")
        return out

    monkeypatch.setattr(built_pipeline.model, "forward", _nan_forward)
    built_pipeline.train_config.max_consecutive_nan = 2

    with (
        pytest.warns(UserWarning, match="non-finite"),
        pytest.raises(RuntimeError, match="First non-finite module") as exc_info,
    ):
        built_pipeline.train(resume=False)

    assert "lm_head" in str(exc_info.value) or "module" in str(exc_info.value)


def test_inspect_batch_reports_real_tokenized_input(built_pipeline):
    reports = built_pipeline.inspect_batch(n=1)

    assert len(reports) == built_pipeline.data_config.batch_size
    row = reports[0]
    assert row["seq_len"] == built_pipeline.data_config.max_len
    assert set(row["out_of_bounds"]) == {"token_ids", "modality_ids"}
    assert isinstance(row["modality_counts"], dict)
    assert isinstance(row["text_preview"], str)


def test_inspect_batch_flags_out_of_range_token_id(built_pipeline):
    real_batch = next(iter(built_pipeline.loader))
    real_batch["input_ids"][0, 0] = 99999  # far past vocab_size

    class _FakeLoader:
        def __iter__(self):
            yield real_batch

    built_pipeline.loader = _FakeLoader()
    reports = built_pipeline.inspect_batch(n=1)

    assert reports[0]["out_of_bounds"]["token_ids"] == [0]
    assert reports[0]["token_id_range"][1] == 99999


def test_inspect_batch_flags_out_of_range_modality_id(built_pipeline):
    real_batch = next(iter(built_pipeline.loader))
    real_batch["modality_ids"][0, 0] = 999  # far past num_modalities

    class _FakeLoader:
        def __iter__(self):
            yield real_batch

    built_pipeline.loader = _FakeLoader()
    reports = built_pipeline.inspect_batch(n=1)

    assert reports[0]["out_of_bounds"]["modality_ids"] == [0]


def test_inspect_batch_exposes_raw_numeric_ids(built_pipeline):
    reports = built_pipeline.inspect_batch(n=1)
    row = reports[0]

    assert isinstance(row["input_ids"], list)
    assert len(row["input_ids"]) == row["seq_len"]
    assert isinstance(row["modality_ids"], list)
    assert len(row["modality_ids"]) == row["seq_len"]
    assert isinstance(row["top_token_ids"], list)
    assert all(isinstance(pair, tuple) and len(pair) == 2 for pair in row["top_token_ids"])
    assert set(row["max_repeat_run"]) == {"id", "length"}


def test_inspect_batch_flags_a_degenerate_repeated_run(built_pipeline):
    real_batch = next(iter(built_pipeline.loader))
    real_batch["mask"][0, :30] = 1  # whatever the shuffle order is, row 0 has 30 real tokens: the run is not padding
    real_batch["mask"][0, 30:] = 0
    real_batch["input_ids"][0, 5:25] = 42  # 20 identical ids in a

    class _FakeLoader:
        def __iter__(self):
            yield real_batch

    built_pipeline.loader = _FakeLoader()
    reports = built_pipeline.inspect_batch(n=1)

    assert reports[0]["max_repeat_run"] == {"id": 42, "length": 20}


def test_inspect_batch_ignores_padding_tail_in_repeat_run(built_pipeline):
    # a padded short example must not be reported as a long repeat run
    real_batch = next(iter(built_pipeline.loader))
    seq_len = real_batch["input_ids"].size(1)
    real_len = 8
    real_batch["mask"][0] = 0
    real_batch["mask"][0, :real_len] = 1
    real_batch["input_ids"][0, real_len:] = built_pipeline.tokenizer.pad_token_id

    class _FakeLoader:
        def __iter__(self):
            yield real_batch

    built_pipeline.loader = _FakeLoader()
    reports = built_pipeline.inspect_batch(n=1)

    assert reports[0]["max_repeat_run"]["length"] < seq_len - real_len


# ------------------------------------------------ control_alternation_report / plot_row
def test_control_alternation_report_runs_without_control_content(built_pipeline):
    report = built_pipeline.control_alternation_report()
    assert report.n_rows_with_control == 0
    assert report.mismatched_rows == []


def test_control_alternation_report_finds_control_rows(tmp_path, model_config, text_examples, rng):
    control_examples = [
        make_example(
            "control",
            action=rng.uniform(-1, 1, 480).astype(np.float32),
            state=rng.uniform(-1, 1, 480).astype(np.float32),
            sample_rate=8000,
        )
        for _ in range(6)
    ]
    data_config = DataConfig(
        text_examples=text_examples, multimodal_examples=control_examples, max_len=100_000, batch_size=2
    )
    train_config = TrainConfig(epochs=1, save_every=3, run_dir=str(tmp_path / "run"))
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    report = pipe.control_alternation_report(sample_size=len(pipe.loader.dataset.ds))

    assert report.n_rows_with_control > 0
    assert report.total_control_samples > 0
    assert report.mismatched_rows == []  # max_len is huge, no window cuts a segment mid-byte


def test_control_alternation_report_invalid_split_raises(built_pipeline):
    with pytest.raises(ValueError, match="split"):
        built_pipeline.control_alternation_report(split="bogus")


def test_plot_row_runs_without_raising(built_pipeline, monkeypatch):
    import matplotlib

    matplotlib.use("Agg")  # headless backend - no display in a test environment
    built_pipeline.plot_row(row=0)  # must not raise


def test_plot_row_invalid_split_raises(built_pipeline):
    with pytest.raises(ValueError, match="split"):
        built_pipeline.plot_row(row=0, split="bogus")


def test_show_random_rows_runs_without_raising(built_pipeline):
    import matplotlib

    matplotlib.use("Agg")
    built_pipeline.show(n=2)  # must not raise


def test_show_filters_by_modality(built_pipeline, capsys):
    import matplotlib

    matplotlib.use("Agg")
    built_pipeline.show(n=2, modality="image")
    out = capsys.readouterr().out
    assert "--- row" in out


def test_show_reports_when_modality_absent(built_pipeline, capsys):
    built_pipeline.show(n=2, modality="video")  # not in built_pipeline's fixtures
    out = capsys.readouterr().out
    assert "no rows with modality" in out


def test_show_invalid_split_raises(built_pipeline):
    with pytest.raises(ValueError, match="split"):
        built_pipeline.show(n=2, split="bogus")


def test_inspect_batch_df_matches_inspect_batch(built_pipeline):
    reports = built_pipeline.inspect_batch(n=1)
    df = built_pipeline.inspect_batch_df(n=1)
    assert len(df) == len(reports)
    assert list(df["row"]) == [r["row"] for r in reports]
    assert "pad_frac" in df.columns


def test_locate_nan_source_returns_none_before_any_skip(built_pipeline):
    assert built_pipeline.locate_nan_source() is None


def test_progress_callback_still_called_on_nonfinite_loss(built_pipeline, monkeypatch):
    def _always_nan(model, batch, **kw):
        return torch.tensor(float("nan"), requires_grad=True)

    monkeypatch.setattr(built_pipeline.hf_trainer, "compute_loss", _always_nan)

    seen_steps = []
    with pytest.warns(UserWarning, match="non-finite"):
        built_pipeline.train(resume=False, progress_callback=lambda step, total, loss: seen_steps.append(step))

    # every batch was skipped, but progress still advances
    assert len(seen_steps) == len(built_pipeline.loader) * built_pipeline.train_config.epochs


def test_last_ckpt_written_every_step(built_pipeline, monkeypatch):
    save_calls = []
    real_save = built_pipeline._save

    def _tracking_save(path, loss_val, epoch=1, wait=True):
        save_calls.append(path.name)
        return real_save(path, loss_val, epoch, wait=wait)

    monkeypatch.setattr(built_pipeline, "_save", _tracking_save)
    built_pipeline.train(resume=False)

    # last.pt is rewritten after every step: any crash mid-run is resumable from the latest state
    last_pt_saves = save_calls.count("last.pt")
    assert last_pt_saves >= len(built_pipeline.log_rows)


def test_best_plain_ce_gated_to_diffusion_stage(built_pipeline, monkeypatch):
    """MAE-phase evaluations never take the best.pt slot; selection opens at the diffusion stage."""

    def fake(self, loader, n, **kw):
        return {"all": 2.5}

    monkeypatch.setattr(pipeline_module, "plain_ce_by_modality", fake)
    built_pipeline.train_config.plain_ce_batches = 2
    built_pipeline._diffusion_start = 10

    # before the diffusion stage starts, even a very low plain CE does not move best_plain_ce
    built_pipeline._log_eval_metrics(9, {"loss": 3.0, "batches": 1})
    assert not math.isfinite(built_pipeline.best_plain_ce)
    assert not (built_pipeline.ckpt_dir / "best.pt").exists()

    # once diffusion runs, the same criterion takes the slot and writes best.pt
    built_pipeline._log_eval_metrics(10, {"loss": 2.6, "batches": 1})
    assert built_pipeline.best_plain_ce == 2.5
    built_pipeline._flush_checkpoint_writes()  # best.pt is written asynchronously (wait=False)
    assert (built_pipeline.ckpt_dir / "best.pt").exists()


@pytest.mark.slow
def test_train_logs_periodic_eval_loss(tmp_path, model_config):
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog " * 10}] * 8
    eval_texts = [{"modality": "text", "text": "a completely different held-out sentence " * 8}] * 4
    data_config = DataConfig(text_examples=texts, max_len=64, batch_size=2)
    eval_data_config = DataConfig(text_examples=eval_texts, max_len=64, batch_size=2)
    train_config = TrainConfig(
        epochs=1,
        save_every=1000,
        eval_every=3,
        eval_batches=1,
        run_dir=str(tmp_path / "run"),
    )
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config, eval_data_config=eval_data_config)
    pipe.build()

    logs = pipe.train(resume=False)

    assert pipe.eval_loader is not None
    assert len(logs) > 3
    assert len(pipe.eval_log_rows) >= 2  # mid-training evals + a final one
    assert all(math.isfinite(row["loss"]) for row in pipe.eval_log_rows)
    assert all(row["batches"] <= 1 for row in pipe.eval_log_rows)
    assert pipe.best_eval_loss == min(row["loss"] for row in pipe.eval_log_rows)
    # mid-training evals land on the eval_every boundary (the final one may not)
    assert all(row["step"] % 3 == 0 for row in pipe.eval_log_rows[:-1])
    assert pipe.eval_log_rows[-1]["step"] == pipe.global_step


# --------------------------------------------------------- fractional-epoch eval cadence
@pytest.mark.slow
def test_eval_every_epochs_default_runs_seven_times_over_full_curriculum(tmp_path, model_config):
    """Default cadence: eval at step 0, then every 0.5 epoch. mae+transition+diffusion=3
    epochs by default -> 6 periodic evals + 1 at start = 7."""
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog"}] * 8
    eval_texts = [{"modality": "text", "text": "a different held-out sentence"}] * 4
    data_config = DataConfig(text_examples=texts, max_len=32, batch_size=2)  # 4 steps/epoch
    eval_data_config = DataConfig(text_examples=eval_texts, max_len=32, batch_size=2)
    train_config = TrainConfig(save_every=1000, eval_batches=1, run_dir=str(tmp_path / "run"))
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config, eval_data_config=eval_data_config)
    pipe.build()
    steps_per_epoch = len(pipe.loader)  # dataset chunking may yield more steps than raw examples

    pipe.train(resume=False)

    eval_every_steps = round(0.5 * steps_per_epoch)
    assert len(pipe.eval_log_rows) == 7
    assert [row["step"] for row in pipe.eval_log_rows] == [i * eval_every_steps for i in range(7)]


def test_eval_at_start_runs_before_the_first_training_step(tmp_path, model_config, text_examples):
    eval_data_config = DataConfig(text_examples=text_examples, max_len=64, batch_size=2)
    data_config = DataConfig(text_examples=text_examples, max_len=64, batch_size=2)
    train_config = TrainConfig(epochs=1, save_every=1000, eval_every_epochs=None, run_dir=str(tmp_path / "run"))
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config, eval_data_config=eval_data_config)
    pipe.build()

    pipe.train(resume=False)

    assert pipe.eval_log_rows[0]["step"] == 0


def test_eval_at_start_false_skips_the_initial_eval(tmp_path, model_config, text_examples):
    eval_data_config = DataConfig(text_examples=text_examples, max_len=64, batch_size=2)
    data_config = DataConfig(text_examples=text_examples, max_len=64, batch_size=2)
    train_config = TrainConfig(
        epochs=1, save_every=1000, eval_every_epochs=None, eval_at_start=False, run_dir=str(tmp_path / "run")
    )
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config, eval_data_config=eval_data_config)
    pipe.build()

    pipe.train(resume=False)

    assert pipe.eval_log_rows == []  # no start eval, and no periodic cadence configured


def test_eval_every_steps_overrides_eval_every_epochs(tmp_path, model_config, text_examples):
    """An explicit eval_every (steps) must win over the eval_every_epochs default."""
    eval_data_config = DataConfig(text_examples=text_examples, max_len=64, batch_size=2)
    data_config = DataConfig(text_examples=text_examples, max_len=64, batch_size=2)
    train_config = TrainConfig(
        epochs=1, save_every=1000, eval_every=1, eval_at_start=False, run_dir=str(tmp_path / "run")
    )
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config, eval_data_config=eval_data_config)
    pipe.build()

    pipe.train(resume=False)

    assert [row["step"] for row in pipe.eval_log_rows] == list(range(1, pipe.global_step + 1))


def test_overfit_test_log_every_prints_step_loss_lines(tmp_path, model_config, capsys):
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog " * 10}] * 16
    data_config = DataConfig(text_examples=texts, max_len=64, batch_size=2)
    train_config = TrainConfig(epochs=1, run_dir=str(tmp_path / "run"))
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    logs = pipe.overfit_test(n_examples=16, steps=10, lr=1e-2, log_every=5)

    out = capsys.readouterr().out
    assert "step 1/10" in out  # first step always printed
    assert "step 6/10" in out  # every log_every-th step printed (0-indexed step 5)
    assert "step 10/10" in out  # final step always printed, even off the log_every cadence
    assert "step 2/10" not in out
    assert len(logs) == 10


def test_overfit_test_log_every_zero_stays_silent(tmp_path, model_config, capsys):
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog " * 10}] * 16
    data_config = DataConfig(text_examples=texts, max_len=64, batch_size=2)
    train_config = TrainConfig(epochs=1, run_dir=str(tmp_path / "run"))
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    pipe.overfit_test(n_examples=16, steps=10, lr=1e-2)  # log_every defaults to 0

    out = capsys.readouterr().out
    assert "step " not in out  # only the final one-line summary should print, not per-step lines


@pytest.mark.slow
def test_overfit_test_drives_loss_down_and_restores_state(tmp_path, model_config):
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog " * 10}] * 16
    data_config = DataConfig(text_examples=texts, max_len=64, batch_size=2)
    train_config = TrainConfig(epochs=1, run_dir=str(tmp_path / "run"))
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    before = copy.deepcopy(pipe.model.state_dict())
    step_before = pipe.global_step
    loader_before = pipe.loader

    logs = pipe.overfit_test(n_examples=16, steps=60, lr=1e-2)

    assert len(logs) == 60
    assert logs[-1]["loss"] < logs[0]["loss"]  # memorization must be happening
    # non-destructive: weights/step/loader all restored for the real run
    for key, val in before.items():
        assert torch.equal(val, pipe.model.state_dict()[key])
    assert pipe.global_step == step_before
    assert pipe.loader is loader_before


def test_overfit_test_default_walks_all_three_active_stages(tmp_path, model_config):
    """No mask_p_max/mask_reweight override: overfit_test() alone should walk the same
    MAE -> transition -> diffusion curriculum as train(), proportionally compressed into `steps`."""
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog " * 10}] * 16
    data_config = DataConfig(text_examples=texts, max_len=64, batch_size=2)
    train_config = TrainConfig(
        mae_epochs=1,
        transition_epochs=1,
        diffusion_epochs=1,
        run_dir=str(tmp_path / "run"),
        mask_mae_p_max=0.3,
        mask_mae_reweight=False,
        mask_p_max=1.0,
        mask_reweight=True,
    )
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    captured_p_max = []
    real_compute_loss = pipe.hf_trainer.compute_loss

    def spy(model, batch, **kw):
        captured_p_max.append(pipe.hf_trainer.mask_p_max)
        return real_compute_loss(model, batch, **kw)

    pipe.hf_trainer.compute_loss = spy
    pipe.overfit_test(n_examples=16, steps=9)  # 1:1:1 epochs -> 3/3/3 steps

    assert captured_p_max[0] == pytest.approx(0.3)  # starts in the MAE regime
    assert captured_p_max == sorted(captured_p_max)  # monotonically rising throughout
    assert captured_p_max[-1] == pytest.approx(1.0)  # ends at the diffusion target


def test_overfit_test_default_skips_stages_with_zero_epochs(tmp_path, model_config):
    """diffusion_epochs=0: overfit_test() should stay in the MAE regime the whole call, one line,
    no notebook-side loop needed to pick which stage(s) to exercise."""
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog " * 10}] * 16
    data_config = DataConfig(text_examples=texts, max_len=64, batch_size=2)
    train_config = TrainConfig(
        mae_epochs=1,
        transition_epochs=0,
        diffusion_epochs=0,
        run_dir=str(tmp_path / "run"),
        mask_mae_p_max=0.3,
        mask_mae_reweight=False,
    )
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    captured_p_max, captured_reweight = [], []
    real_compute_loss = pipe.hf_trainer.compute_loss

    def spy(model, batch, **kw):
        captured_p_max.append(pipe.hf_trainer.mask_p_max)
        captured_reweight.append(pipe.hf_trainer.mask_reweight)
        return real_compute_loss(model, batch, **kw)

    pipe.hf_trainer.compute_loss = spy
    pipe.overfit_test(n_examples=16, steps=5)

    # the 5 training steps come first; later calls are the reference-loss yardstick
    assert all(v == pytest.approx(0.3) for v in captured_p_max[:5])
    assert all(v == pytest.approx(0.0) for v in captured_reweight[:5])


def test_overfit_test_mask_override_is_applied_and_restored(tmp_path, model_config):
    """mask_p_max/mask_reweight overrides (MAE vs diffusion) apply during the call, then revert."""
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog " * 10}] * 16
    data_config = DataConfig(text_examples=texts, max_len=64, batch_size=2)
    train_config = TrainConfig(epochs=1, run_dir=str(tmp_path / "run"), mask_p_max=1.0, mask_reweight=True)
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    captured_p_max = []
    captured_reweight = []
    real_compute_loss = pipe.hf_trainer.compute_loss

    def spy(model, batch, **kw):
        captured_p_max.append(pipe.hf_trainer.mask_p_max)
        captured_reweight.append(pipe.hf_trainer.mask_reweight)
        return real_compute_loss(model, batch, **kw)

    pipe.hf_trainer.compute_loss = spy
    pipe.overfit_test(n_examples=16, steps=3, mask_p_max=0.3, mask_reweight=False)

    assert all(v == 0.3 for v in captured_p_max[:3])  # later calls are the reference-loss yardstick
    assert all(v == 0.0 for v in captured_reweight[:3])  # continuous blend factor now, not a bool identity
    # restored to the pipe's original (Stage 2 / diffusion) settings after the call
    assert pipe.hf_trainer.mask_p_max == 1.0
    assert pipe.hf_trainer.mask_reweight is True


def test_overfit_test_freeze_callback_runs_once_per_step_before_the_step(tmp_path, model_config):
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog " * 10}] * 16
    data_config = DataConfig(text_examples=texts, max_len=64, batch_size=2)
    train_config = TrainConfig(epochs=1, run_dir=str(tmp_path / "run"))
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    seen_steps = []
    pipe.overfit_test(n_examples=16, steps=4, mask_p_max=0.3, mask_reweight=False, freeze_callback=seen_steps.append)

    assert seen_steps == [0, 1, 2, 3]


def test_overfit_test_freeze_callback_can_freeze_a_parameter_mid_run(tmp_path, model_config):
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog " * 10}] * 16
    data_config = DataConfig(text_examples=texts, max_len=64, batch_size=2)
    train_config = TrainConfig(epochs=1, run_dir=str(tmp_path / "run"))
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()
    target = next(iter(pipe.model.parameters()))

    def freeze_at_step_2(step):
        if step == 2:
            target.requires_grad_(False)

    pipe.overfit_test(n_examples=16, steps=4, mask_p_max=0.3, mask_reweight=False, freeze_callback=freeze_at_step_2)

    assert target.requires_grad is False


def test_train_without_eval_config_skips_eval(tmp_path, model_config, text_examples):
    data_config = DataConfig(text_examples=text_examples, max_len=64, batch_size=2)
    train_config = TrainConfig(epochs=1, save_every=1000, eval_every=1, run_dir=str(tmp_path / "run"))
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()

    pipe.train(resume=False)

    assert pipe.eval_loader is None
    assert pipe.eval_log_rows == []


def test_train_does_not_step_optimizer_on_nonfinite_loss(built_pipeline, monkeypatch):
    before = {k: v.clone() for k, v in built_pipeline.model.state_dict().items()}

    def _always_nan(model, batch, **kw):
        return torch.tensor(float("nan"), requires_grad=True)

    monkeypatch.setattr(built_pipeline.hf_trainer, "compute_loss", _always_nan)

    with pytest.warns(UserWarning, match="non-finite"):
        built_pipeline.train(resume=False)

    after = built_pipeline.model.state_dict()
    for key, val in before.items():
        assert torch.equal(val, after[key]), f"param {key} changed despite every batch being non-finite"


def test_preview_tokenized_runs_without_raising(built_pipeline, monkeypatch):
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    built_pipeline.preview_tokenized(n=3, split="train")
    built_pipeline.preview_tokenized(n=2, modality="control", split="train")


def test_train_raises_clear_error_when_dataset_is_smaller_than_one_batch(tmp_path, model_config, text_examples):
    data_config = DataConfig(text_examples=text_examples[:1], max_len=64, batch_size=64, drop_last=True)
    train_config = TrainConfig(epochs=1, run_dir=str(tmp_path / "run"))
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)

    pipe.build()

    with pytest.raises(ValueError, match="no training batch"):
        pipe.train()


def test_overfit_test_reports_reference_loss_and_keeps_mask_path(tmp_path, model_config):
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog " * 10}] * 16
    data_config = DataConfig(text_examples=texts, max_len=64, batch_size=2)
    train_config = TrainConfig(epochs=1, run_dir=str(tmp_path / "run"), mask_path="cubic", mask_reweight=False)
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()
    pipe.overfit_test(n_examples=16, steps=3, mask_p_max=1.0, mask_reweight=False)
    assert math.isfinite(pipe.overfit_reference_loss) and pipe.hf_trainer.mask_path == "cubic"


def test_train_config_rejects_unknown_mask_path():
    with pytest.raises(ValueError, match="mask_path"):
        TrainConfig(mask_path="quadratic")


def test_overfit_test_reports_sampling_accuracy_for_both_samplers(tmp_path, model_config):
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog " * 10}] * 16
    data_config = DataConfig(text_examples=texts, max_len=64, batch_size=2)
    pipe = KairosMultimodalPipeline(model_config, data_config, TrainConfig(epochs=1, run_dir=str(tmp_path / "run")))
    pipe.build()
    pipe.overfit_test(n_examples=16, steps=3, mask_p_max=1.0, mask_reweight=False)
    assert set(pipe.overfit_sampling_accuracy) == {"dfm_8", "gen_8", "dfm_16", "gen_16"}
    assert all(0.0 <= v <= 1.0 for v in pipe.overfit_sampling_accuracy.values())


def test_overfit_test_is_reproducible_for_a_fixed_seed(tmp_path, model_config):
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog " * 10}] * 16
    data_config = DataConfig(text_examples=texts, max_len=64, batch_size=2)
    pipe = KairosMultimodalPipeline(model_config, data_config, TrainConfig(epochs=1, run_dir=str(tmp_path / "run")))
    pipe.build()
    runs, accs = [], []
    for _ in range(2):
        runs.append(pipe.overfit_test(n_examples=16, steps=4, seed=3, mask_p_max=1.0, mask_reweight=False))
        accs.append(pipe.overfit_sampling_accuracy)
    assert [r["loss"] for r in runs[0]] == [r["loss"] for r in runs[1]]
    assert accs[0] == accs[1]


def test_overfit_test_reports_heldout_loss_only_on_unseen_examples(tmp_path, model_config):
    texts = [{"modality": "text", "text": f"passage {i} " + "abcdefgh" * 12} for i in range(24)]
    data_config = DataConfig(text_examples=texts, max_len=64, batch_size=2)
    pipe = KairosMultimodalPipeline(model_config, data_config, TrainConfig(epochs=1, run_dir=str(tmp_path / "run")))
    pipe.build()
    pipe.overfit_test(n_examples=8, steps=3, mask_p_max=1.0, mask_reweight=False, heldout=6)
    assert math.isfinite(pipe.overfit_heldout_loss)
    pipe.overfit_test(n_examples=8, steps=3, mask_p_max=1.0, mask_reweight=False)
    assert pipe.overfit_heldout_loss is None


def test_train_config_rejects_unknown_optimizer_and_sampling():
    with pytest.raises(ValueError, match="optimizer"):
        TrainConfig(optimizer="sgd")
    with pytest.raises(ValueError, match="mask_sampling"):
        TrainConfig(mask_sampling="sobol")
    assert TrainConfig(adam_betas=[0.9, 0.95]).adam_betas == (0.9, 0.95)


def test_overfit_test_runs_with_muon_hybrid_warmup_and_stratified_sampling(tmp_path, model_config):
    texts = [{"modality": "text", "text": "the quick brown fox jumps over the lazy dog " * 10}] * 16
    data_config = DataConfig(text_examples=texts, max_len=64, batch_size=2)
    train_config = TrainConfig(
        epochs=1, run_dir=str(tmp_path / "run"), optimizer="muon_hybrid", warmup_frac=0.2, mask_sampling="stratified"
    )
    pipe = KairosMultimodalPipeline(model_config, data_config, train_config)
    pipe.build()
    logs = pipe.overfit_test(n_examples=16, steps=5, mask_p_max=1.0, mask_reweight=False)
    assert all(math.isfinite(r["loss"]) for r in logs) and math.isfinite(pipe.overfit_reference_loss)
    assert pipe.hf_trainer.mask_sampling == "stratified"
