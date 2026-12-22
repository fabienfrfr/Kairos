import importlib.util
import json
import sys
from pathlib import Path

import pytest

import kairos.launch as lg

_ROOT = Path(__file__).parents[1]
BLACKWELL = {
    "name": "NVIDIA GeForce RTX 5060 Ti",
    "capability": (12, 0),
    "total_mb": 16 * 1024,
    "arch_list": ["sm_80", "sm_90", "sm_120"],
    "torch": "2.9.0+cu128",
    "cuda": "12.8",
}


def _opts(*argv):
    return lg.parse(list(argv))


# ---- the machine
def test_a_torch_build_without_the_gpu_architecture_is_refused_with_the_fix():
    assert lg.arch_problem(BLACKWELL) is None
    old = {**BLACKWELL, "arch_list": ["sm_80", "sm_90"], "torch": "2.5.1+cu124", "cuda": "12.4"}
    message = lg.arch_problem(old)
    assert "12.0" in message and "--torch-backend=auto" in message
    rocm = {**old, "arch_list": ["gfx942"], "torch": "2.13.0+rocm10.0.0", "cuda": None, "hip": "6.3"}
    assert lg.arch_problem(rocm) is None


def test_without_triton_the_triton_paths_are_turned_off_and_windows_gets_no_workers():
    env, overrides = lg.environment(triton_ok=False, windows=True)
    assert env["KAIROS_ATTN_BACKEND"] == "eager" and env["PYTHONUTF8"] == "1"
    assert overrides == ["train.compile_model=false", "data.num_workers=0"]
    env, overrides = lg.environment(triton_ok=True, windows=False)
    assert "KAIROS_ATTN_BACKEND" not in env and overrides == []


def test_batch_size_is_the_fastest_that_leaves_memory_to_spare():
    results = [
        {"batch_size": 4, "tokens_per_sec": 1000, "peak_cuda_mb": 2000, "finite": True},
        {"batch_size": 8, "tokens_per_sec": 1800, "peak_cuda_mb": 6000, "finite": True},
        {"batch_size": 16, "tokens_per_sec": 2500, "peak_cuda_mb": 15000, "finite": True},  # above 80% of 16 GB
        {"batch_size": 32, "oom": True},
    ]
    assert lg.pick_batch_size(results, total_mb=16 * 1024) == 8
    assert lg.pick_batch_size(results, total_mb=24 * 1024) == 16
    with pytest.raises(lg.LaunchError, match="no tested batch size"):
        lg.pick_batch_size([{"batch_size": 2, "oom": True}], total_mb=8 * 1024)


def test_changed_hyperparameters_fork_off_an_existing_run_folder(tmp_path):
    # same derived name as before, but train.lr changed -> the folder must fork instead of silently resuming
    stages = ["--set", "train.mae_epochs=0", "--set", "train.transition_epochs=0", "--set", "train.diffusion_epochs=1"]
    run_dir = ["--set", f"train.run_dir={tmp_path / 'runs' / 'pilot-diffusion'}"]
    argv = stages + run_dir + ["--set", "train.lr=0.003"]

    cfg = lg.merged_config("configs/pretrain_real.yaml", argv)
    assert lg.base_run_name(cfg) == "pilot-diffusion"
    (tmp_path / "runs/pilot-diffusion").mkdir(parents=True)
    (tmp_path / "runs/pilot-diffusion/training_config.json").write_text(
        json.dumps({"model_config": cfg["model"], "train_config": {**cfg["train"], "lr": 0.01}, "data_config": cfg["data"]}, default=str)
    )

    assert lg._experiment_diff(cfg, json.loads((tmp_path / "runs/pilot-diffusion/training_config.json").read_text())) == [
        ("train.lr", 0.003)
    ]
    assert _opts(*argv).name == "pilot-diffusion-lr0.003"

    # unchanged config -> same name, plain resume
    (tmp_path / "runs/pilot-diffusion/training_config.json").write_text(
        json.dumps({"model_config": cfg["model"], "train_config": cfg["train"], "data_config": cfg["data"]}, default=str)
    )
    assert _opts(*argv).name == "pilot-diffusion"


def test_the_training_command_resumes_by_itself_and_pushes_only_when_asked():
    cmd = lg.train_command("configs/pretrain_real.yaml", "real_01", ["data.batch_size=8"], push=False)
    assert cmd[3:8] == ["pretrain", "configs/pretrain_real.yaml", "--name", "real_01", "--no-push"]
    assert "--force-restart" not in cmd and cmd[-2:] == ["--set", "data.batch_size=8"]
    assert "--push" in lg.train_command("c.yaml", "n", [], push=True)


# ---- Hugging Face
class FakeHub:
    """huggingface_hub with a scripted state: who is logged in, whether login works, who may write."""

    def __init__(self, token=None, valid=True, login_gives_valid=True, can_write=True):
        self.token, self.valid, self.login_gives_valid, self.can_write = token, valid, login_gives_valid, can_write
        self.calls = []

    def get_token(self):
        return self.token

    def login(self, **kwargs):
        self.calls.append("login")
        self.token, self.valid = "hf_new", self.login_gives_valid

    def HfApi(self):  # mirrors the real module
        hub = self

        class Api:
            def whoami(self):
                if not hub.token or not hub.valid:
                    raise RuntimeError("401 Unauthorized")
                return {"name": "someone"}

            def create_repo(self, repo_id, private=False, exist_ok=False):
                hub.calls.append(("create_repo", repo_id, private))
                if not hub.can_write:
                    raise RuntimeError("403 Forbidden")

        return Api()


def test_a_valid_token_is_enough_and_the_repo_is_checked(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    hub = FakeHub(token="hf_ok")
    assert lg.ensure_hf_ready("me/kairos", private=True, hub=hub, interactive=False) == "someone"
    assert hub.calls == [("create_repo", "me/kairos", True)]


def test_without_a_token_the_login_starts_first_and_then_the_repo_is_checked(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    hub = FakeHub()
    lg.ensure_hf_ready("me/kairos", private=False, hub=hub, interactive=True)
    assert hub.calls[0] == "login" and hub.calls[1][0] == "create_repo"


def test_an_expired_token_also_triggers_the_login(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    hub = FakeHub(token="hf_old", valid=False)
    lg.ensure_hf_ready("me/kairos", private=False, hub=hub, interactive=True)
    assert hub.calls[0] == "login"


def test_without_a_terminal_the_launch_stops_before_training_and_says_what_to_set(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(lg.LaunchError, match="HF_TOKEN"):
        lg.ensure_hf_ready("me/kairos", private=False, hub=FakeHub(), interactive=False)


def test_a_login_that_gives_no_valid_token_and_a_read_only_token_are_reported(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(lg.LaunchError, match="did not give a valid token"):
        lg.ensure_hf_ready("me/kairos", False, hub=FakeHub(login_gives_valid=False), interactive=True)
    with pytest.raises(lg.LaunchError, match="needs write access"):
        lg.ensure_hf_ready("me/kairos", False, hub=FakeHub(token="hf_ro", can_write=False), interactive=True)


def test_a_malformed_repo_id_is_refused_before_anything_else():
    with pytest.raises(lg.LaunchError, match="user/name"):
        lg.ensure_hf_ready("not a repo", False, hub=FakeHub(), interactive=True)


# ---- the launch
def _patch_machine(monkeypatch, tmp_path, gpu=BLACKWELL, triton=False):
    monkeypatch.setattr(lg, "detect_gpu", lambda: gpu)
    monkeypatch.setattr(lg, "triton_available", lambda: triton)
    monkeypatch.setattr(lg, "prepare_data", lambda *a, **k: "datasets: present")
    monkeypatch.setattr(lg, "run_dir_for", lambda *a: tmp_path / "run")


def test_without_a_gpu_the_launch_explains_the_smoke_test_and_the_cpu_flag(monkeypatch, capsys, tmp_path):
    _patch_machine(monkeypatch, tmp_path, gpu=None)
    assert lg.main([]) == 2
    err = capsys.readouterr().err
    assert "--smoke" in err and "--cpu" in err


def test_check_prints_the_command_and_changes_nothing(monkeypatch, capsys, tmp_path):
    _patch_machine(monkeypatch, tmp_path)
    monkeypatch.setattr(lg, "run", lambda *a, **k: pytest.fail("nothing must run"))
    assert lg.main(["--check", "--batch-size", "8", "--name", "t1"]) == 0
    out = capsys.readouterr().out
    assert (
        "RTX 5060 Ti" in out and "data.batch_size=8" in out and "--name t1" in out and "train.plain_ce_batches=4" in out
    )


def test_push_adds_the_hub_settings_after_the_login_check(monkeypatch, capsys, tmp_path):
    _patch_machine(monkeypatch, tmp_path)
    seen = []
    monkeypatch.setattr(lg, "ensure_hf_ready", lambda repo, private, **k: seen.append((repo, private)) or "me")
    assert lg.main(["--check", "--batch-size", "8", "--push", "me/kairos", "--private"]) == 0
    out = capsys.readouterr().out
    assert seen == [("me/kairos", True)]
    assert "train.hub_repo_id=me/kairos" in out and "train.hub_push_every_ckpt=true" in out and "--push" in out


def test_a_failed_hub_check_stops_the_launch_before_the_data_and_the_training(monkeypatch, capsys, tmp_path):
    _patch_machine(monkeypatch, tmp_path)
    monkeypatch.setattr(lg, "prepare_data", lambda *a, **k: pytest.fail("data before the Hub check"))

    def refuse(*a, **k):
        raise lg.LaunchError("not logged in")

    monkeypatch.setattr(lg, "ensure_hf_ready", refuse)
    assert lg.main(["--push", "me/kairos"]) == 2
    assert "not logged in" in capsys.readouterr().err


def test_the_batch_size_is_measured_once_then_kept_for_every_resume(monkeypatch, tmp_path):
    _patch_machine(monkeypatch, tmp_path)
    monkeypatch.setattr(lg, "run_dir_for", lambda *a: tmp_path)
    bench = tmp_path / "bench.json"
    calls = []

    def fake_run(cmd, env_extra):
        calls.append(cmd)
        if cmd[1].endswith("check_pretraining_readiness.py"):
            bench.write_text(json.dumps({"results": [{"batch_size": 8, "tokens_per_sec": 5, "peak_cuda_mb": 100}]}))
        return 0

    monkeypatch.setattr(lg, "run", fake_run)
    assert lg.main(["--name", "r1", "--bench-out", str(bench)]) == 0
    assert len(calls) == 2 and "data.batch_size=8" in calls[1]
    assert json.loads((tmp_path / "launch.json").read_text())["batch_size"] == 8
    calls.clear()
    assert lg.main(["--name", "r1", "--bench-out", str(bench)]) == 0  # second launch: no measurement
    assert len(calls) == 1 and "data.batch_size=8" in calls[0]
    assert lg.main(["--name", "r1", "--batch-size", "16"]) == 2  # another batch size would break the resume position


def test_a_crash_tells_how_to_resume(monkeypatch, capsys, tmp_path):
    _patch_machine(monkeypatch, tmp_path)
    monkeypatch.setattr(lg, "run_dir_for", lambda *a: tmp_path)
    monkeypatch.setattr(lg, "run", lambda *a, **k: 1)
    assert lg.main(["--batch-size", "4"]) == 1
    assert "Launch the same command again" in capsys.readouterr().out


def test_the_smoke_test_is_tiny_and_runs_without_a_gpu(monkeypatch, capsys, tmp_path):
    _patch_machine(monkeypatch, tmp_path, gpu=None)
    monkeypatch.setattr(lg, "run", lambda *a, **k: pytest.fail("--check does not train"))
    assert lg.main(["--smoke", "--check"]) == 0
    out = capsys.readouterr().out
    assert "--name smoke" in out and "train.max_steps=12" in out and "train.compile_model=false" in out


# ---- the entry point
def _train_module():
    spec = importlib.util.spec_from_file_location("train_entry", _ROOT / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_train_py_needs_only_the_standard_library_until_the_environment_is_ready():
    source = (_ROOT / "train.py").read_text(encoding="utf-8")
    top = source.split("def venv_python")[0]
    assert "import torch" not in top and "import kairos" not in top
    module = _train_module()
    assert "--torch-backend=auto" in source and module.MIN_PYTHON == "3.12"
    assert module.venv_python().parts[-2:] in {("Scripts", "python.exe"), ("bin", "python")}


def test_the_bootstrap_is_skipped_when_the_environment_is_ready_and_unchanged(monkeypatch, tmp_path):
    module = _train_module()
    monkeypatch.setattr(module, "VENV", tmp_path)
    monkeypatch.setattr(module, "STAMP", tmp_path / ".kairos_installed")
    py = module.venv_python()
    py.parent.mkdir(parents=True)
    py.write_text("")
    module.STAMP.write_text(module.fingerprint())
    monkeypatch.setattr(module, "sh", lambda *a, **k: pytest.fail("nothing to install"))
    assert module.bootstrap() == py
    assert sys.version_info >= (3, 12)
