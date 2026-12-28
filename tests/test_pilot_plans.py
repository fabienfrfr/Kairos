import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(_ROOT / "scripts" / "experiments"))
import memorization_isolation as iso
import pilot_plans

_RESULTS = _ROOT / "docs" / "experiments" / "results"


def _tex() -> str:
    return (_ROOT / "docs" / "paper" / "kairos_paper.tex").read_text(encoding="utf-8")


def test_saved_plans_are_those_the_scripts_write():
    for name, plan in pilot_plans.plans().items():
        assert json.loads((pilot_plans.PLANS / f"{name}.json").read_text()) == json.loads(json.dumps(plan)), name


@pytest.mark.paper_numbers
def test_learning_curve_runs_follow_their_plan():
    plan = pilot_plans.plans()["learning_curves"]["plan"]
    for seed in plan["seeds"]:
        config = json.loads((_RESULTS / f"learning_curves/learning_curves_real_seed{seed}.json").read_text())["config"]
        for key in ("rows", "steps", "batch_size", "lr", "eval_every"):
            assert config[key] == plan[key], key
        assert config["seed"] == seed


@pytest.mark.paper_numbers
def test_memorization_runs_follow_their_plan():
    plan = pilot_plans.plans()["memorization_scaling"]["plan"]
    for n in plan["sizes"]:
        config = json.loads((_RESULTS / "memorization_scaling" / f"n{n}.json").read_text())["config"]
        assert (config["rows"], config["batch_size"], config["lr"], config["seed"]) == (n, 1, plan["lr"], plan["seed"])
        assert config["eval_batches"] == plan["eval_batches"][str(n)]


@pytest.mark.parametrize("lr", [0.001, 0.003, 0.008])
def test_lr_seed_runs_exist_for_every_planned_pair(lr):
    plan = pilot_plans.plans()["lr_seeds"]["plan"]
    assert lr in plan["lrs"]
    for seed in plan["seeds"]:
        run = json.loads((_RESULTS / "lr_seeds" / f"lr{lr}_seed{seed}.json").read_text())
        assert run["seed"] == seed


def test_large_floors_are_quoted_in_the_paper():
    floors = json.loads((_RESULTS / "learning_curves/unigram_floor_large.json").read_text())
    for name in ("Text", "Image", "Video", "Audio", "Lidar", "Control"):
        row = next(line for line in _tex().split("\n") if line.startswith(f"{name} & ") and line.count("&") == 4)
        assert row.rstrip(" \\").endswith(f"{floors[name.upper()]['large']:.2f}"), name


@pytest.mark.paper_numbers
def test_isolation_arms_follow_their_plan_and_the_table_is_in_the_paper():
    summary = iso.summarize()
    assert list(summary) == list(iso.ARMS)
    tex = _tex()
    for line in iso.table_latex(summary).split("\n"):
        assert line in tex, line
    for arm, value in summary.items():
        for seed in iso.seeds_of(arm):
            config = json.loads(iso.result_path(arm, seed).read_text())["config"]
            assert (config["rows"], config["batch_size"], config["lr"], config["seed"]) == (
                len(iso.ARMS[arm]),
                1,
                0.008,
                seed,
            )
        assert value["seeds"] == len(iso.seeds_of(arm))
        if len(iso.ARMS[arm]) == 1:
            assert max(max(v) for v in value["by_modality"].values()) < 0.14, arm
