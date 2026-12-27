"""2-process torchrun/gloo smoke test for the DDP train path; skipped unless KAIROS_DDP_SMOKE=1."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("KAIROS_DDP_SMOKE") != "1",
        reason="set KAIROS_DDP_SMOKE=1 to run the 2-process torchrun smoke test",
    ),
    pytest.mark.skipif(
        torch.cuda.device_count() == 1,
        # one shared GPU between two ranks makes gloo/CUDA segfault on this Windows build (no NCCL);
        # multi-GPU Linux/WSL and GPU-less CI runners exercise the same code properly
        reason="needs ≥2 CUDA devices (or none) to run two real DDP processes",
    ),
]


def _run_torchrun(tmp_path, script, *args):
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=2",
        "--rdzv-backend=c10d",
        str(script),
        *args,
    ]
    return subprocess.run(cmd, cwd=Path(__file__).parent.parent, capture_output=True, text=True, timeout=600, check=False)


def test_ddp_two_process_smoke(tmp_path):
    main_script = Path(__file__).parent / "ddp_smoke_main.py"
    result = _run_torchrun(tmp_path, main_script, str(tmp_path / "ddp_run"))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "RESULT rank=0 ok steps=10" in result.stdout
    assert "RESULT rank=1 ok steps=10" in result.stdout


def test_ddp_one_rank_nan_keeps_every_rank_in_sync(tmp_path):
    """A NaN on a single rank must make every rank skip the step, never corrupt one side."""
    main_script = Path(__file__).parent / "ddp_nan_main.py"
    result = _run_torchrun(tmp_path, main_script, str(tmp_path / "ddp_nan_run"))
    assert result.returncode == 0, result.stdout + result.stderr
    stdout = result.stdout
    # rank 1 got non-finite grads and refused to step; rank 0 alone would have stepped
    assert "RESULT rank=0 local_step=True consensus_step=False" in stdout
    assert "RESULT rank=1 local_step=False consensus_step=False" in stdout
    # the MIN all_reduce gave both ranks the same verdict, and nothing ever stepped
    assert stdout.count("consensus_step=False") == 2
    # so the model weights are still identical on every rank
    assert stdout.count("fingerprint_synced=True") == 2


def test_launch_ddp_spawns_torchrun_job(tmp_path):
    """tau sends fresh configs through launch_ddp's pickled-job path (kairos/_entry_ddp.py)."""
    from kairos.modeling import KairosConfig
    from kairos.pipeline import DataConfig, TrainConfig, launch_ddp

    texts = [{"modality": "text", "text": f"sentence {i} padded to a few dozen tokens."} for i in range(8)]
    model_config = KairosConfig(d_model=16, n_heads=2, n_layers=1, num_modalities=8, use_memory_gate=True)
    data_config = DataConfig(text_examples=texts, max_len=64, batch_size=2, num_workers=0)
    train_config = TrainConfig(epochs=1, mae_epochs=0, transition_epochs=0, run_dir=str(tmp_path / "run"))

    launch_ddp(model_config, data_config, None, train_config, n_proc=2)
    log = Path(train_config.run_dir) / "train_ddp.log"
    assert log.exists()
    assert "training complete - steps:" in log.read_text()


def test_pipe_train_forces_ddp_launch_and_rehydrates(tmp_path):
    """pipe.train(ddp_launch=True) spawns the job, replays progress_callback, and pulls results back."""
    from kairos.modeling import KairosConfig
    from kairos.pipeline import DataConfig, KairosMultimodalPipeline, TrainConfig

    texts = [{"modality": "text", "text": f"sentence {i} padded to a few dozen tokens."} for i in range(8)]
    cfg = KairosConfig(d_model=16, n_heads=2, n_layers=1, num_modalities=8, use_memory_gate=True)
    tc = TrainConfig(epochs=1, mae_epochs=0, transition_epochs=0, run_dir=str(tmp_path / "run"), eval_at_start=False)
    pipe = KairosMultimodalPipeline(
        cfg,
        DataConfig(text_examples=texts, max_len=64, batch_size=2, num_workers=0),
        tc,
    )
    pipe.build()
    assert not pipe.distributed

    steps = []
    logs = pipe.train(resume=False, ddp_launch=True, n_proc=2, progress_callback=lambda s, t, l: steps.append((s, t, l)))
    assert steps, "progress_callback was never replayed from the DDP log"
    assert {s for s, _, _ in steps} == {1, 2}
    assert pipe.global_step == 2
    assert len(logs) == 2
    assert pipe.best_loss < float("inf")
    assert (tmp_path / "run" / "ddp_job" / "results.pkl").exists()