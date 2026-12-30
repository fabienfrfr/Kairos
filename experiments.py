#!/usr/bin/env python3
"""One command for every non-GPU experiment, writing straight into this repository; the sibling of train.py.

    python experiments.py                     run everything, resuming where it stopped (Ctrl-C is safe)
    python experiments.py --status            count the finished runs
    python experiments.py --list              show the steps
    python experiments.py --only flow curves  run only these steps

Results go to docs/experiments/results/ (commit them); checkpoints go to .work/ (ignored by git). The model fixes are
set in configs/. fig:pilots is not included (GPU).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import train  # same environment bootstrap as the pretraining entry point

ROOT = Path(__file__).resolve().parent
S = "scripts/experiments"
NOLIMIT = "1000000"
RESULTS = Path("docs/experiments/results")
THRESHOLDS = (1.0, 0.5, 0.1, 0.05, 0.01)
CONVERGENCE = f"{S}/run_convergence_experiments.py"


def steps(work: Path) -> dict[str, list[list[str]]]:
    """Step name -> script calls. Every script skips the runs it has already finished."""
    spec = ["--source", "hf", "--spec", "configs/pretrain_real.yaml"]
    memiso = [f"{S}/memorization_isolation.py"]
    grid = f"{S}/modality_scale_grid.py"
    limit = ["--budget-s", NOLIMIT]
    lr_seeds = [
        [f"{S}/check_pretraining_readiness.py", "train", *spec, "--max-per-modality", "10", "--batch-size", "4",
         "--lr", lr, "--seed", str(seed), "--run-dir", str(work / "lr_seeds" / f"lr{lr}_seed{seed}"),
         "--out", str(RESULTS / "lr_seeds" / f"lr{lr}_seed{seed}.json")]
        for lr in ("0.001", "0.003", "0.008")
        for seed in (0, 1)
    ]  # fmt: skip
    curves = [
        [f"{S}/learning_curves.py", "run", "--seed", str(seed), "--eval-every", "25", *limit,
         "--work", str(work / "curves" / f"seed{seed}"),
         "--out", str(RESULTS / "learning_curves" / f"learning_curves_real_seed{seed}.json")]
        for seed in (0, 1, 2)
    ]  # fmt: skip
    return {
        "data": [[f"{S}/check_pretraining_readiness.py", "data", *spec]],
        **{name: [[CONVERGENCE, name]] for name in ("tables", "flow", "heldout", "curriculum")},
        "report": [[CONVERGENCE, "report"]],
        "sweeps": [[f"{S}/run_tab_sweeps.py"]],
        "ablation": [[f"{S}/run_fix_ablation.py"]],
        "optimizers": [[f"{S}/run_training_algorithms.py", c] for c in ("sweep", "final", "report")],
        "overfit": [[f"{S}/overfit_suite.py"], [f"{S}/overfit_report.py"], [f"{S}/make_heatmaps.py"]],
        "memscale": [
            [f"{S}/memorization_scaling.py", c, "--work", str(work / "memscale"), *limit] for c in ("run", "plot")
        ],
        "memiso": [[*memiso, c, "--work", str(work / "memiso"), *limit] for c in ("run", "table")],
        "lr_seeds": lr_seeds,
        "scale_grid": [[grid, c, "--work", str(work / "scale_grid"), *limit] for c in ("run", "table", "plot")],
        "curves": curves,
        "stride": [[f"{S}/run_stride_sweep.py", "--fixes"]],
        # PNG copies of the paper figures; needs poppler's pdftoppm
        "figures": [[f"{S}/render_paper_figs.py"]] if shutil.which("pdftoppm") else [],
    }


def finished(cmd: list[str], root: Path) -> bool:
    """For the two scripts that would redo a finished run: true when its `--out` is already complete."""
    if "--out" not in cmd or "memorization" in cmd[0]:
        return False
    out = root / cmd[cmd.index("--out") + 1]
    if not out.exists():
        return False
    return "train" in cmd or json.loads(out.read_text()).get("complete", False)


def environment() -> str:
    """The python to run the experiments with: train.py's environment, plus the project's `notebook` extra
    (pyproject.toml), which holds the plotting packages."""
    python = sys.executable if train.ready() else str(train.bootstrap())
    probe = [python, "-c", "import matplotlib, tqdm"]
    if subprocess.run(probe, capture_output=True, check=False).returncode != 0:
        local = ROOT / ".venv-uv" / ("Scripts/uv.exe" if os.name == "nt" else "bin/uv")
        uv = shutil.which("uv") or (str(local) if local.exists() else None)
        # --torch-backend=auto, as in train.py: keeps the torch build that matches this machine
        install = (
            [uv, "pip", "install", "--python", python, "--torch-backend=auto"]
            if uv
            else [python, "-m", "pip", "install"]
        )
        train.sh([*install, "-e", ".[notebook]"], "installing the project's notebook extra")
    return python


def drop_runs_without_steps(results: Path) -> None:
    """Deletes finished runs that did not keep their loss at every step, so that they are run again."""
    folders = ("overfit", "memorization_scaling", "memorization_isolation", "scale_grid", "learning_curves",
               "lr_seeds", "stride_sweep/fixed")  # fmt: skip
    for folder in folders:
        for path in sorted((results / folder).rglob("*.json")):
            run = json.loads(path.read_text())
            is_run = isinstance(run, dict) and ("log" in run or "ce_after" in run)
            if is_run and "step_loss" not in run:
                print(f"rerun (no per-step loss): {path.relative_to(results)}")
                path.unlink()


def write_thresholds(folder: Path) -> None:
    """First step at which each per-step loss curve goes below each threshold (null: never)."""
    table = {}
    curves = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "curves").glob("*.json"))}
    for path in sorted(folder.rglob("*.json")):
        run = json.loads(path.read_text())
        if isinstance(run, dict) and "step_loss" in run:
            curves[path.relative_to(folder).with_suffix("").as_posix()] = run["step_loss"]
    for name, curve in curves.items():
        table[name] = {str(t): next((i for i, x in enumerate(curve, 1) if x < t), None) for t in THRESHOLDS}
    (folder / "threshold_steps.json").write_text(json.dumps(table, indent=1) + "\n")


def status(results: Path) -> str:
    """Finished runs counted in the results folder."""
    lines = [f"finished runs in {results}:"]
    totals = {"tables": 26, "flow": 12, "heldout": 12, "curriculum": 4, "tab_sweeps": 20, "fix_ablation": 56}
    for name, total in totals.items():
        path = results / f"{name}.json"
        lines.append(f"  {name:12} {len(json.loads(path.read_text())) if path.exists() else 0}/{total}")
    log = results / "training_algorithms.jsonl"
    lines.append(
        f"  {'optimizers':12} {sum('"curve"' in x for x in log.read_text().splitlines()) if log.exists() else 0}/62"
    )
    lines.append(f"  {'lr_seeds':12} {len(list((results / 'lr_seeds').glob('*.json')))}/6")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", metavar="STEP", help="run only these steps")
    parser.add_argument("--list", action="store_true", help="show the steps and exit")
    parser.add_argument("--status", action="store_true", help="count the finished runs and exit")
    parser.add_argument("--thresholds", action="store_true", help="only rewrite threshold_steps.json")
    args = parser.parse_args()
    plan = steps(ROOT / ".work")
    if args.list:
        print("\n".join(plan))
        return
    if unknown := set(args.only or []) - set(plan):
        parser.error(f"unknown steps {sorted(unknown)}; see --list")
    if args.status:
        print(status(ROOT / RESULTS))
        return
    if args.thresholds:
        write_thresholds(ROOT / RESULTS)
        return
    python = environment()
    env = os.environ | {"PYTHONPATH": str(ROOT)}
    drop_runs_without_steps(ROOT / RESULTS)
    for name in args.only or plan:
        for cmd in plan[name]:
            if finished(cmd, ROOT):
                print(f"[{name}] already done: {cmd[cmd.index('--out') + 1]}", flush=True)
                continue
            (ROOT / RESULTS / "lr_seeds").mkdir(parents=True, exist_ok=True)
            if name == "lr_seeds":  # 33 steps: restart, a resumed call would only keep the last steps' losses
                shutil.rmtree(cmd[cmd.index("--run-dir") + 1], ignore_errors=True)
            print(f"[{name}] python {' '.join(cmd)}", flush=True)
            if subprocess.run([python, *cmd], cwd=ROOT, env=env, check=False).returncode != 0:
                sys.exit(f"step '{name}' failed (see above); run the same command again to resume.")
            if name == "lr_seeds":  # this script keeps about 100 MB of checkpoints per finished run
                shutil.rmtree(cmd[cmd.index("--run-dir") + 1], ignore_errors=True)
        write_thresholds(ROOT / RESULTS)
    print(f"done: results in {ROOT / RESULTS}")


if __name__ == "__main__":
    main()
