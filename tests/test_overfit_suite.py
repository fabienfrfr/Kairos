import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "experiments"))
import overfit_suite as of


def test_commands_run_the_text_ablations_then_measure_then_each_explore_stage_then_the_report():
    cmds = of.commands(list(of.PARTS), "hf", None)
    assert [(Path(c[2]).name, c[3]) for c in cmds[:2]] == [("run_convergence_experiments.py", "tables")] * 1 + [
        ("run_convergence_experiments.py", "flow")
    ]
    tail = cmds[len(of.TEXT) :]
    assert tail[0][3] == "measure" and [c[c.index("--stage") + 1] for c in tail[1:-1]] == list(of.EXPLORE_PARTS)
    assert Path(tail[-1][2]).name == "overfit_report.py"
    assert all("overfit.yaml" in c[c.index("--plan") + 1] for c in tail[:-1])


def test_commands_pass_the_budget_and_keep_only_the_requested_parts():
    cmds = of.commands(["scale"], "synthetic", 120)
    assert (
        [c[3] for c in cmds] == ["measure", "run"] and cmds[1][-2:] == ["--budget-s", "120"] and "synthetic" in cmds[1]
    )


def test_overfit_plan_tries_every_factor_of_the_scale_search():
    import yaml

    root = Path(__file__).parents[1] / "configs"
    over = {s["name"]: s for s in yaml.safe_load((root / "overfit.yaml").read_text())["stages"]}
    scale = next(s for s in yaml.safe_load((root / "explore.yaml").read_text())["stages"] if s["name"] == "scale")
    assert over["scale"]["factors"] == scale["space"]["scale"] and not over["multimodal"]["stop_on_fail"]
