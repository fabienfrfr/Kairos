import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import overfit_suite as of


def test_commands_cover_text_ablations_then_the_explore_stages_in_order():
    cmds = of.commands(list(of.PARTS), "hf", None)
    names = [(Path(c[2]).name, c[3]) for c in cmds]
    assert names[0] == ("run_convergence_experiments.py", "tables") and len(cmds) == len(of.TEXT) + 2
    assert [c[c.index("--stage") + 1] for c in cmds[-2:]] == ["multimodal", "scale"]
    assert all("overfit.yaml" in c[c.index("--plan") + 1] for c in cmds[-2:])


def test_commands_pass_the_budget_and_keep_only_the_requested_parts():
    cmds = of.commands(["scale"], "synthetic", 120)
    assert len(cmds) == 1 and cmds[0][-2:] == ["--budget-s", "120"] and "synthetic" in cmds[0]


def test_overfit_plan_tries_every_factor_of_the_scale_search():
    import yaml

    root = Path(__file__).parents[1] / "configs"
    over = {s["name"]: s for s in yaml.safe_load((root / "overfit.yaml").read_text())["stages"]}
    scale = next(s for s in yaml.safe_load((root / "explore.yaml").read_text())["stages"] if s["name"] == "scale")
    assert over["scale"]["factors"] == scale["space"]["scale"] and not over["multimodal"]["stop_on_fail"]
