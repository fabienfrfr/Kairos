"""Every overfit test in one command: text ablations (already run), one example per modality, per scale factor."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
RESULTS = ROOT / "docs" / "experiments" / "results" / "overfit"
TEXT = [
    ["run_convergence_experiments.py", "tables"],
    ["run_convergence_experiments.py", "flow"],
    ["run_convergence_experiments.py", "heldout"],
    ["run_convergence_experiments.py", "curriculum"],
    ["run_training_algorithms.py", "sweep"],
    ["run_training_algorithms.py", "final"],
]
EXPLORE_PARTS = ("multimodal", "scale", "scale_equal", "text_crop", "lr_probe")
PARTS = ("text", *EXPLORE_PARTS)


def commands(parts: list[str], source: str, budget_s: float | None) -> list[list[str]]:
    """Shell commands for the requested parts, in order; finished runs are skipped by each script."""
    budget = ["--budget-s", str(budget_s)] if budget_s else []
    py = [sys.executable, "-u"]
    out = []
    if "text" in parts:
        out += [[*py, str(ROOT / "scripts" / "experiments" / s), cmd, *budget] for s, cmd in TEXT]
    wanted = [part for part in EXPLORE_PARTS if part in parts]
    explore = [*py, str(ROOT / "scripts" / "experiments" / "explore.py")]
    common = ["--plan", str(ROOT / "configs" / "overfit.yaml"), "--source", source, "--results", str(RESULTS)]
    if wanted:
        out.append([*explore, "measure", *common])
    out += [[*explore, "run", *common, "--stage", part, *budget] for part in wanted]
    if "scale_equal" in wanted:
        out.append([*py, str(ROOT / "scripts" / "experiments" / "overfit_report.py")])
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part", nargs="+", choices=PARTS, default=list(PARTS))
    p.add_argument("--source", choices=["synthetic", "hf"], default="hf")
    p.add_argument("--budget-s", type=float, default=0, help="per command; 0 = no limit; rerun to resume")
    opts = p.parse_args(argv)
    for cmd in commands(opts.part, opts.source, opts.budget_s):
        print(f"\n>>> {' '.join(Path(c).name if c.endswith('.py') else c for c in cmd[2:])}", flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT)
    print("\nreports: docs/experiments/results/overfit/report.md and docs/experiments/README.md (text ablations)")


if __name__ == "__main__":
    main()
