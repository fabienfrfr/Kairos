import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(_ROOT / "scripts" / "training"))
import train_gpu as tg

BLACKWELL = {
    "name": "NVIDIA GeForce RTX 5060 Ti",
    "capability": (12, 0),
    "total_mb": 16 * 1024,
    "arch_list": ["sm_80", "sm_90", "sm_120"],
    "torch": "2.9.0+cu128",
    "cuda": "12.8",
}


def test_a_torch_build_without_the_gpu_architecture_is_refused_with_the_fix():
    assert tg.arch_problem(BLACKWELL) is None
    old = {**BLACKWELL, "arch_list": ["sm_80", "sm_90"], "torch": "2.5.1+cu124", "cuda": "12.4"}
    message = tg.arch_problem(old)
    assert "12.0" in message and "--torch-backend=auto" in message


def test_without_triton_the_triton_paths_are_turned_off_and_windows_gets_no_workers():
    env, overrides = tg.environment(triton_ok=False, windows=True)
    assert env["KAIROS_ATTN_BACKEND"] == "eager" and env["PYTHONUTF8"] == "1"
    assert overrides == ["train.compile_model=false", "data.num_workers=0"]
    env, overrides = tg.environment(triton_ok=True, windows=False)
    assert "KAIROS_ATTN_BACKEND" not in env and overrides == []


def test_batch_size_is_the_fastest_that_leaves_memory_to_spare():
    results = [
        {"batch_size": 4, "tokens_per_sec": 1000, "peak_cuda_mb": 2000, "finite": True},
        {"batch_size": 8, "tokens_per_sec": 1800, "peak_cuda_mb": 6000, "finite": True},
        {"batch_size": 16, "tokens_per_sec": 2500, "peak_cuda_mb": 15000, "finite": True},  # above 80% of 16 GB
        {"batch_size": 32, "oom": True},
    ]
    assert tg.pick_batch_size(results, total_mb=16 * 1024) == 8
    assert tg.pick_batch_size(results, total_mb=24 * 1024) == 16
    with pytest.raises(RuntimeError, match="no tested batch size"):
        tg.pick_batch_size([{"batch_size": 2, "oom": True}], total_mb=8 * 1024)


def test_the_training_command_is_kairos_pretrain_without_push_and_with_the_overrides():
    cmd = tg.train_command("configs/pretrain_real.yaml", "real_01", 8, ["train.compile_model=false"])
    assert cmd[1:2] == ["-c"] and cmd[3:8] == [
        "pretrain",
        "configs/pretrain_real.yaml",
        "--no-push",
        "--name",
        "real_01",
    ]
    sets = [cmd[i + 1] for i, x in enumerate(cmd) if x == "--set"]
    assert sets == ["data.batch_size=8", "train.compile_model=false"]


def test_the_bench_uses_the_real_data_and_no_compile_without_triton():
    cmd = tg.bench_command("configs/pretrain_real.yaml", True, Path("gpu_bench.json"))
    assert cmd[cmd.index("--source") + 1] == "hf" and cmd[cmd.index("--spec") + 1] == "configs/pretrain_real.yaml"
    assert "--no-compile" in cmd and "--no-compile" not in tg.bench_command("c.yaml", False, Path("o.json"))


def test_main_without_a_gpu_explains_what_to_do(monkeypatch, capsys):
    monkeypatch.setattr(tg, "detect_gpu", lambda: None)
    assert tg.main(["--dry-run"]) == 2
    assert "train.bat" in capsys.readouterr().err


def test_main_dry_run_prints_the_command_without_running_anything(monkeypatch, capsys):
    monkeypatch.setattr(tg, "detect_gpu", lambda: BLACKWELL)
    monkeypatch.setattr(tg, "triton_available", lambda: False)
    monkeypatch.setattr(tg, "run", lambda *a, **k: pytest.fail("nothing must run"))
    assert tg.main(["--dry-run", "--batch-size", "8", "--name", "t1"]) == 0
    out = capsys.readouterr().out
    assert "RTX 5060 Ti" in out and "data.batch_size=8" in out and "--name t1" in out


def test_main_measures_then_trains_with_the_chosen_batch_size(monkeypatch, tmp_path):
    monkeypatch.setattr(tg, "detect_gpu", lambda: BLACKWELL)
    monkeypatch.setattr(tg, "triton_available", lambda: True)
    bench = tmp_path / "bench.json"
    calls = []

    def fake_run(cmd, env_extra):
        calls.append(cmd)
        if "bench" in cmd:
            bench.write_text(json.dumps({"results": [{"batch_size": 8, "tokens_per_sec": 5, "peak_cuda_mb": 100}]}))
        return 0

    monkeypatch.setattr(tg, "run", fake_run)
    assert tg.main(["--bench-out", str(bench)]) == 0
    assert len(calls) == 2 and "data.batch_size=8" in calls[1]


def test_the_windows_launcher_installs_the_cuda_torch_and_calls_the_python_script():
    ps1 = (_ROOT / "train.ps1").read_text(encoding="utf-8")
    assert "--torch-backend=auto" in ps1 and "scripts\\training\\train_gpu.py" in ps1 and "nvidia-smi" in ps1
    bat = (_ROOT / "train.bat").read_bytes()
    assert b"train.ps1" in bat and b"\r\n" in bat
