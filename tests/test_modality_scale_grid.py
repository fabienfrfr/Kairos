import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(_ROOT / "scripts"))
import modality_scale_grid as grid


def test_steps_to_half_drop_finds_the_first_step_or_none():
    assert grid.steps_to_half_drop([0, 10, 20, 30], [5.7, 5.2, 5.0, 4.9]) == 10
    assert grid.steps_to_half_drop([0, 10, 20, 30], [5.7, 5.6, 5.3, 5.0]) == 20
    assert grid.steps_to_half_drop([0, 10, 20], [5.7, 5.68, 5.69]) is None  # below the minimum drop


def test_summarize_reads_start_end_and_half_step_from_a_log():
    log = [
        {"step": s, "ce": {sp: {"by_modality": {"VIDEO": v}} for sp in ("train", "heldout")}}
        for s, v in ((0, 5.6), (10, 5.0), (20, 4.8))
    ]
    result = {"log": log, "train_rows": 8, "train_tokens": 800, "windows": {"train": 2}}
    out = grid.summarize(result, "video_caption", 4)
    assert (
        out["tokens_per_row"] == 100
        and out["train"]["start"] == 5.6
        and out["train"]["end"] == 4.8
        and out["train"]["half_step"] == 10
    )


def test_grid_results_are_complete_and_quoted_in_the_paper():
    summaries = grid.load_summaries()
    assert [(s["modality"], s["factor"]) for s in summaries] == grid.jobs()
    tex = (_ROOT / "docs" / "paper" / "kairos_paper.tex").read_text(encoding="utf-8")
    for line in grid.table_latex(summaries).split("\n"):
        assert line in tex, line
    stored = json.loads((_ROOT / "docs" / "experiments" / "results" / "scale_grid_summary.json").read_text())
    assert [(s["modality"], s["factor"]) for s in stored] == grid.jobs()
    by = {(s["modality"], s["factor"]): s for s in summaries}
    assert round(by[("control", 4)]["unseen"]["end"] - by[("control", 4)]["unseen"]["start"], 2) == pytest.approx(
        -0.12, abs=0.011
    )
    # "at the untrained value or above": within 0.02 nat of ln 290 = 5.67 at the lowest (image, factor 1: 5.66)
    assert all(by[(m, f)]["unseen"]["end"] >= 5.65 for m in ("image_caption", "video_caption") for f in grid.GRID[m])


def test_plot_writes_a_pdf(tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "grid.pdf"
    grid.plot(grid.load_summaries(), str(out))
    assert out.read_bytes().startswith(b"%PDF")
