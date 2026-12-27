import json
import zipfile

import pytest

import kairos.report as kr
from kairos.metrics import MetricsLog


def _run(tmp_path, crash_after=None):
    """A run of 6 steps: launch 1 stops (crash) after step 4 having checkpointed step 3, launch 2 resumes at step 3."""
    log = MetricsLog(tmp_path / "metrics.jsonl")
    floors = {"TEXT": {"floor": 3.4, "train_tokens": 100, "heldout_tokens": 50}}
    log.event("start", resumed=False, step=0, epoch=1, total_steps=6, steps_per_epoch=3, windows=6, eval_windows=2, batch_size=2,
              max_len=256, parameters=1000, train_config={"run_dir": "checkpoints/x/real_01"}, unigram_floors=floors)  # fmt: skip

    def ev(step, ce):
        return {
            "step": step,
            "eval_loss": ce + 1,
            "plain_ce": {s: {"all": ce, "by_modality": {"TEXT": ce}} for s in ("train", "heldout")},
        }

    log.event("eval", **ev(0, 5.7))
    for step in range(1, 5):
        log.step(step, 1, 6.0 - step, 1e-3, step * 512)
    log.event("end", step=4, completed=False, seconds=10.0)
    log.event("start", resumed=True, step=3, epoch=1, total_steps=6, steps_per_epoch=3, windows=6, eval_windows=2, batch_size=2,
              max_len=256, parameters=1000, train_config={"run_dir": "checkpoints/x/real_01"})  # fmt: skip
    for step in range(4, 7):
        log.step(step, 2, 6.0 - step + 0.01, 1e-3, step * 512)
    log.event("eval", **ev(6, 4.2))
    log.event("end", step=6, completed=True, seconds=8.0)
    log.close()
    (tmp_path / "launch.json").write_text(json.dumps({"batch_size": 2}))


def test_the_summary_counts_launches_resumes_and_keeps_the_last_record_of_a_recomputed_step(tmp_path):
    _run(tmp_path)
    from kairos.metrics import read_metrics

    s = kr.summarize(read_metrics(tmp_path / "metrics.jsonl"))
    assert (s["steps"], s["launches"], s["resumes"], s["completed"]) == (6, 2, 1, True)
    assert s["tokens_total"] == 6 * 512 and s["train_seconds"] == pytest.approx(18.0)
    assert s["first_loss"] == 5.0 and s["unigram_floors"]["TEXT"]["floor"] == 3.4 and s["last_eval"]["step"] == 6


def test_an_unfinished_run_is_reported_as_not_completed(tmp_path):
    log = MetricsLog(tmp_path / "metrics.jsonl")
    log.event("start", resumed=False, step=0, epoch=1, total_steps=9, train_config={})
    log.step(1, 1, 5.0, 1e-3, 512)
    log.close()
    from kairos.metrics import read_metrics

    assert kr.summarize(read_metrics(tmp_path / "metrics.jsonl"))["completed"] is False


def test_the_zip_holds_what_the_paper_needs(tmp_path):
    _run(tmp_path)
    out = kr.build_report(tmp_path)
    names = set(zipfile.ZipFile(out).namelist())
    assert {"summary.json", "steps.csv", "evals.csv", "metrics.jsonl", "launch.json"} <= names
    z = zipfile.ZipFile(out)
    rows = z.read("steps.csv").decode().strip().splitlines()
    assert len(rows) == 1 + 6  # one row per step, the recomputed step 4 once
    header = z.read("evals.csv").decode().splitlines()[0].split(",")
    assert "heldout_TEXT" in header and "train_all" in header


def test_a_run_that_never_started_says_to_train_first(tmp_path):
    with pytest.raises(ValueError, match="train first"):
        kr.build_report(tmp_path)
