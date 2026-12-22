"""Hermetic check that scripts/pilot_curves.py pulls run curves straight off a git branch."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from pilot_curves import RUNS_FOLDER, extract


@pytest.fixture
def fake_repo(tmp_path):
    repo = tmp_path / "repo"
    base = repo / RUNS_FOLDER / "good-run"
    base.mkdir(parents=True)
    rows = [json.dumps({"event": "start", "step": 0})]
    rows += [json.dumps({"event": "step", "step": i, "epoch": i / 10.0, "loss": 5.0 - 0.01 * i, "lr": 0.001}) for i in range(1, 6)]
    rows += [json.dumps({"event": "eval", "step": 4, "eval_loss": 4.9}), json.dumps({"event": "end", "completed": True, "best_loss": 4.4})]
    (base / "metrics.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (base / "training_config.json").write_text(json.dumps({"train_config": {"lr": 0.001, "epochs": 2}}), encoding="utf-8")
    (base / "launch.json").write_text(json.dumps({"overrides": ["train.lr=0.001"], "gpu": "RTX"}), encoding="utf-8")
    # a run folder without metrics.jsonl must be ignored, not crash
    (repo / RUNS_FOLDER / "no-metrics").mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q", "-b", "mirror"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@test", "commit", "-q", "-m", "fake"],
        check=True,
    )
    return repo


def test_extract_reads_curves_from_branch(fake_repo):
    result = extract(fake_repo, "mirror")
    assert set(result["runs"]) == {"good-run"}  # no-metrics folder skipped
    entry = result["runs"]["good-run"]
    assert entry["completed"] is True
    assert entry["final_step"] == 5
    assert entry["train_loss"]["loss"] == [4.99, 4.98, 4.97, 4.96, 4.95]
    assert entry["train_loss"]["step"] == [1, 2, 3, 4, 5]
    assert entry["eval"][0]["eval_loss"] == 4.9
    assert entry["config"]["epochs"] == 2
    assert entry["overrides"] == ["train.lr=0.001"]
    assert entry["gpu"] == "RTX"
    assert entry["best_loss"] == 4.4


def test_extract_missing_metrics_returns_empty(fake_repo):
    result = extract(fake_repo, "no-such-ref")  # git fails, but no exception
    assert result["runs"] == {}