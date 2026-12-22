import re
from pathlib import Path

_MAKEFILE = (Path(__file__).resolve().parents[1] / "Makefile").read_text()


def _recipe(target):
    match = re.search(rf"^{target}:.*\n((?:\t.*\n)+)", _MAKEFILE, re.MULTILINE)
    assert match, f"missing make target: {target}"
    return match.group(1)


def test_coverage_target_includes_slow_tests():
    assert "--runslow" in _recipe("coverage")


def test_converge_target_includes_slow_tests():
    assert "--runslow" in _recipe("converge")


def test_test_slow_target_selects_slow_marker():
    assert "-m slow" in _recipe("test-slow")


def test_default_test_target_stays_fast():
    assert "--runslow" not in _recipe("test")


def test_explore_target_runs_the_staged_search():
    assert "scripts/experiments/explore.py run" in _recipe("explore")


def test_training_targets_keep_the_rocm_torch_build():
    assert "$(UV_TORCH_EXTRA)" in _recipe("explore")


def test_overfit_target_runs_the_suite_with_the_gpu_build():
    recipe = _recipe("overfit")
    assert "scripts/experiments/overfit_suite.py" in recipe and "$(UV_TORCH_EXTRA)" in recipe


def test_heatmaps_target_builds_the_paper_figures():
    assert "scripts/experiments/make_heatmaps.py" in _recipe("heatmaps")
