import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(_ROOT / "scripts"))
import learning_curves as lc
import modality_scale_grid as grid


def test_gain_is_floor_minus_unseen_ce():
    log = [
        {"step": s, "ce": {sp: {"by_modality": {"VIDEO": v}} for sp in ("train", "heldout")}}
        for s, v in ((0, 5.6), (10, 5.0))
    ]
    result = {"log": log, "windows": {"train": 1}, "grid": {"floor": 5.2, "floor_large": 5.1}}
    out = grid.summarize(result, "video_caption", 4)
    assert out["gain"] == pytest.approx([-0.4, 0.2])
    assert out["gain_large"] == pytest.approx([-0.5, 0.1])


def test_grid_is_complete_equal_length_and_quoted_in_the_paper():
    summaries = grid.load_summaries()
    assert [(s["modality"], s["factor"]) for s in summaries] == grid.jobs()
    for modality in grid.ORDER:
        sizes = [
            s[k]
            for s in summaries
            if s["modality"] == modality
            for k in ("train_tokens_per_row", "heldout_tokens_per_row")
        ]
        assert max(sizes) <= 1.12 * min(sizes), modality
    tex = (_ROOT / "docs" / "paper" / "kairos_paper.tex").read_text(encoding="utf-8")
    for line in grid.table_latex(summaries).split("\n"):
        assert line in tex, line
    assert all(s["gain"][-1] < 0 and s["gain_large"][-1] < 0 for s in summaries)


def test_plot_writes_a_pdf(tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "grid.pdf"
    grid.plot(grid.load_summaries(), str(out))
    assert out.read_bytes().startswith(b"%PDF")


def test_aggregate_seeds_returns_mean_and_range_and_rejects_other_schedules():
    def run(value, step=0):
        return {"log": [{"step": step, "ce": {"train": {"all": value}}}]}

    assert lc.aggregate_seeds([run(1.0), run(3.0)], "train", "all") == ([0], [2.0], [1.0], [3.0])
    with pytest.raises(ValueError):
        lc.aggregate_seeds([run(1.0), run(1.0, step=5)], "train", "all")


def test_plot_seeds_writes_a_pdf(tmp_path):
    pytest.importorskip("matplotlib")
    results = _ROOT / "docs" / "experiments" / "results"
    paths = [str(results / f"learning_curves_real_seed{s}.json") for s in range(3)]
    assert all(json.loads(Path(p).read_text())["complete"] for p in paths)
    out = tmp_path / "curves.pdf"
    lc.plot_seeds(paths, str(out))
    assert out.read_bytes().startswith(b"%PDF")
