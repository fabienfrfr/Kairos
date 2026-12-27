"""Hermetic check that scripts/experiments/pilot_analysis.py summarizes learning_curves JSONs."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "experiments"))

from pilot_analysis import summarize

# (train_all, train_TEXT, heldout_all, heldout_TEXT) at steps 0/10/20
PAIRS = [(5.0, 6.0, 4.5, 6.0), (4.0, 5.0, 4.2, 5.5), (3.0, 4.0, 4.0, 4.6)]


def write_run(path: Path, shift: float, steps: list[int] | None = None) -> None:
    schedule = steps if steps is not None else [0, 10, 20]
    recs = []
    for i, step in enumerate(schedule):
        if i >= len(PAIRS):
            break
        a, b, c, d = (x + shift for x in PAIRS[i])
        recs.append(
            {
                "step": step,
                "ce": {
                    "train": {"all": a, "by_modality": {"TEXT": b}},
                    "heldout": {"all": c, "by_modality": {"TEXT": d}},
                },
            }
        )
    path.write_text(json.dumps({"log": recs, "unigram_floor": {"TEXT": 5.0 + shift}}), encoding="utf-8")


@pytest.fixture
def two_runs(tmp_path):
    p0, p1 = tmp_path / "run0.json", tmp_path / "run1.json"
    write_run(p0, 0.0)
    write_run(p1, 0.1)
    return [str(p0), str(p1)]


def test_summarize_reports_mean_range_and_floor(two_runs):
    summary = summarize(two_runs)
    entry = summary["splits"]["train"]["TEXT"]
    assert entry["mean"] == pytest.approx(4.05)
    assert (entry["min"], entry["max"]) == (pytest.approx(4.0), pytest.approx(4.1))
    assert entry["floor_mean"] == pytest.approx(5.05)
    assert summary["splits"]["heldout"]["TEXT"]["mean"] == pytest.approx(4.65)


def test_summarize_tail_slope_and_gap(two_runs):
    summary = summarize(two_runs, window=3)
    assert all(s == pytest.approx(-10.0) for s in summary["splits"]["train"]["TEXT"]["slopes"])
    assert all(s == pytest.approx(-7.0) for s in summary["splits"]["heldout"]["TEXT"]["slopes"])
    assert summary["gap_heldout_minus_train_last"]["TEXT"] == [pytest.approx(0.6), pytest.approx(0.6)]


def test_single_run_rejected(tmp_path):
    p = tmp_path / "one.json"
    write_run(p, 0.0)
    with pytest.raises(ValueError):
        summarize([str(p)])


def test_mixed_schedules_rejected(tmp_path):
    p0, p1 = tmp_path / "a.json", tmp_path / "b.json"
    write_run(p0, 0.0, steps=[0, 10])
    write_run(p1, 0.0, steps=[0, 20, 40])
    with pytest.raises(ValueError):
        summarize([str(p0), str(p1)])
