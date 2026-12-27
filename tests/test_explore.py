import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "experiments"))
import explore as ex


def test_explore_plan_covers_every_stage_in_order():
    import yaml

    plan = yaml.safe_load((Path(__file__).parents[1] / "configs" / "explore.yaml").read_text())
    assert [s["name"] for s in plan["stages"]] == ["overfit", "noise", "scale", "optim", "mixture", "capacity"]


def test_log_prints_and_appends_a_timestamped_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ex, "RESULTS", tmp_path)
    ex.log("stage noise")
    ex.log("done")
    lines = (tmp_path / "explore.log").read_text().splitlines()
    assert len(lines) == 2 and lines[0].endswith("stage noise") and lines[0].startswith("[")
    assert "done" in capsys.readouterr().out


def test_device_report_names_the_build_and_whether_a_gpu_is_visible():
    torch = pytest.importorskip("torch")
    line, gpu = ex.device_report()
    assert line.startswith(f"torch {torch.__version__}") and gpu == torch.cuda.is_available()


def test_report_lists_the_overfit_check_before_the_search():
    state = {
        "overrides": {}, "scale": {"lidar": 4}, "done": ["overfit"],
        "stages": {
            "overfit": {"lidar": {'{"scale": 4}': {"start": 5.7, "end": 0.3, "pass": True}}},
            "noise": {"mixed": {"winner": {}, "current": {}, "gain_new": [0.1], "gain_current": [0.0], "adopt": False}},
        },
    }  # fmt: skip
    text = ex.report(state)
    assert '| lidar | {"scale": 4} |  | 5.70 | 0.30 | yes |' in text and text.index("Memorised") < text.index("Winner")


def test_report_without_search_stage_shows_only_the_overfit_table():
    state = {
        "overrides": {},
        "scale": {},
        "done": [],
        "stages": {"o": {"lidar": {"{}": {"start": 5.7, "end": 5.0, "pass": False}}}},
    }
    assert "Winner" not in ex.report(state) and "| NO |" in ex.report(state)


def test_overfit_plan_has_an_equal_length_scale_stage_with_the_extended_control_grid():
    import yaml

    plan = yaml.safe_load((Path(__file__).parents[1] / "configs" / "overfit.yaml").read_text())
    stages = {s["name"]: s for s in plan["stages"]}
    assert stages["scale_equal"]["crop_tokens"] == "coarsest" and stages["scale"]["factors"]["control"][-2:] == [32, 64]


class _Bar:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def update(self, n):
        pass


def _explorer(tmp_path, monkeypatch, end_ce):
    """An Explorer without data or training: run_one returns a canned two-point curve."""
    monkeypatch.setattr(ex, "RESULTS", tmp_path)
    e = object.__new__(ex.Explorer)
    e.plan = {"seeds": 1}
    e.rows = {"text": ([{}], [{}]), "audio_caption": ([{}], [{}])}
    e.state = {"scale": {"audio_caption": 32}, "overrides": {}, "done": [], "stages": {}}
    e.state_path = tmp_path / "state.json"
    e.bar = lambda *_: _Bar()

    def run_one(stage, target, overrides, seed, steps, rows=None):
        ce = {ex.KEY[target]: end_ce[target]}
        return {
            "log": [{"ce": {"train": {"by_modality": {ex.KEY[target]: 5.7}}}}, {"ce": {"train": {"by_modality": ce}}}]
        }

    e.run_one = run_one
    return e


def test_run_overfit_covers_text_without_a_factor_and_every_factor_of_the_other_modalities(tmp_path, monkeypatch):
    e = _explorer(tmp_path, monkeypatch, {"text": 0.1, "audio_caption": 3.0})
    stage = {
        "name": "o",
        "steps": 5,
        "factors": {"audio_caption": [8]},
        "space": {"train.noise_kind": ["mask"]},
        "stop_on_fail": False,
    }
    out = e.run_overfit({**stage, "modalities": ["text", "audio_caption"]})
    assert list(out) == ["text", "audio_caption"] and len(out["text"]) == 1 and len(out["audio_caption"]) == 2
    assert [r["pass"] for r in out["text"].values()] == [True] and not any(
        r["pass"] for r in out["audio_caption"].values()
    )


def test_run_overfit_stops_when_a_variant_cannot_memorise_unless_told_otherwise(tmp_path, monkeypatch):
    e = _explorer(tmp_path, monkeypatch, {"text": 3.0, "audio_caption": 3.0})
    stage = {"name": "o", "steps": 5, "modalities": ["text"], "space": {"train.noise_kind": ["mask"]}}
    with pytest.raises(ex.Stop):
        e.run_overfit(stage)
