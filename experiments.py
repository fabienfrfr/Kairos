#!/usr/bin/env python3
"""One command for every non-GPU experiment with the three model fixes; the sibling of train.py.

    python experiments.py                     run everything, resuming where it stopped (Ctrl-C is safe)
    python experiments.py --list              show the steps
    python experiments.py --status            count the finished runs
    python experiments.py --only flow curves  run only these steps
    python experiments.py --thresholds        rewrite threshold_steps.json from the per-step loss curves

It works in a copy of the repository (../kairos-fixed, or --dest): the fixes are enabled in that copy's YAML files,
and the runs in docs/experiments/results_fixed are reused. The current configs, results and paper are not modified.
fig:pilots is not included (GPU).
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
FIXES = "  codec_mixer_residual: true\n  absolute_positions: true\n  tie_word_embeddings: false\n"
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
        "optimizers": [[f"{S}/run_training_algorithms.py", c] for c in ("sweep", "final", "report")],
        "overfit": [[f"{S}/overfit_suite.py"], [f"{S}/overfit_report.py"], [f"{S}/make_heatmaps.py"]],
        "memscale": [[f"{S}/memorization_scaling.py", c, "--work", str(work / "memscale"), *limit] for c in ("run", "plot")],
        "memiso": [[*memiso, c, "--work", str(work / "memiso"), *limit] for c in ("run", "table")],
        "lr_seeds": lr_seeds,
        "scale_grid": [[grid, c, "--work", str(work / "scale_grid"), *limit] for c in ("run", "table", "plot")],
        "curves": curves,
        "stride": [[f"{S}/run_stride_sweep.py", "--fixes"]],
    }


def finished(cmd: list[str], dest: Path) -> bool:
    """For the two scripts that would redo a finished run: true when its `--out` is already complete."""
    if "--out" not in cmd or "memorization" in cmd[0]:
        return False
    out = dest / cmd[cmd.index("--out") + 1]
    if not out.exists():
        return False
    return "train" in cmd or json.loads(out.read_text()).get("complete", False)


def write_thresholds(folder: Path) -> None:
    """First step at which each per-step loss curve goes below each threshold (null: never)."""
    table = {}
    for path in sorted((folder / "curves").glob("*.json")):
        curve = json.loads(path.read_text())
        table[path.stem] = {str(t): next((i for i, x in enumerate(curve, 1) if x < t), None) for t in THRESHOLDS}
    (folder / "threshold_steps.json").write_text(json.dumps(table, indent=1) + "\n")


def status(dest: Path) -> str:
    """Finished runs counted in the working copy (or in the shipped results before the first launch)."""
    results = dest / RESULTS if (dest / ".ready").exists() else ROOT / "docs/experiments/results_fixed"
    lines = [f"finished runs in {results}:"]
    totals = {"tables": 26, "flow": 12, "heldout": 12, "curriculum": 4, "tab_sweeps": 20}
    for name, total in totals.items():
        path = results / f"{name}.json"
        lines.append(f"  {name:12} {len(json.loads(path.read_text())) if path.exists() else 0}/{total}")
    log = results / "training_algorithms.jsonl"
    lines.append(f"  {'optimizers':12} {len(log.read_text().splitlines()) if log.exists() else 0}/62")
    lines.append(f"  {'lr_seeds':12} {len(list((results / 'lr_seeds').glob('*.json')))}/6")
    return "\n".join(lines)


def prepare(dest: Path) -> None:
    """Creates the working copy once: fixes on, old results removed, finished fixed runs copied in."""
    if (dest / ".ready").exists():
        return
    skip = shutil.ignore_patterns(".git", ".venv*", "data", "checkpoints", "__pycache__")
    shutil.copytree(ROOT, dest, ignore=skip, dirs_exist_ok=True)
    if (ROOT / "data").is_dir() and not (dest / "data").exists():
        try:
            (dest / "data").symlink_to(ROOT / "data", target_is_directory=True)
        except OSError:  # Windows without the symlink privilege
            shutil.copytree(ROOT / "data", dest / "data")
    for config in [*dest.glob("configs/pretrain*.yaml"), *dest.glob("configs/ablations/*.yaml")]:
        text = config.read_text(encoding="utf-8")
        if "absolute_positions" not in text:
            config.write_text(text.replace("\nmodel:\n", "\nmodel:\n" + FIXES), encoding="utf-8")
    results = dest / RESULTS
    for name in ("overfit", "explore", "scale_grid", "memorization_scaling", "memorization_isolation", "lr_seeds",
                 "learning_curves", "curves"):  # fmt: skip
        shutil.rmtree(results / name, ignore_errors=True)
    for name in ("tables", "flow", "heldout", "curriculum", "tab_sweeps"):
        for path in results.glob(f"{name}*.json"):
            path.unlink()
    (results / "training_algorithms.jsonl").unlink(missing_ok=True)
    seed = dest / "docs/experiments/results_fixed"
    if seed.is_dir():
        shutil.copytree(seed, results, dirs_exist_ok=True)
        for path in (results / "overfit").rglob("*.json"):  # half-done runs have no checkpoint here
            if '"complete": false' in path.read_text():
                path.unlink()
    (dest / ".ready").touch()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", metavar="STEP", help="run only these steps")
    parser.add_argument("--list", action="store_true", help="show the steps and exit")
    parser.add_argument("--status", action="store_true", help="count the finished runs and exit")
    parser.add_argument("--thresholds", action="store_true", help="only rewrite threshold_steps.json")
    parser.add_argument("--dest", type=Path, default=ROOT.parent / "kairos-fixed", help="working copy")
    args = parser.parse_args()
    dest = args.dest.resolve()
    plan = steps(dest / ".work")
    if args.list:
        print("\n".join(plan))
        return
    if unknown := set(args.only or []) - set(plan):
        parser.error(f"unknown steps {sorted(unknown)}; see --list")
    if args.status:
        print(status(dest))
        return
    if args.thresholds:
        write_thresholds(dest / RESULTS)
        return
    python = sys.executable if train.ready() else str(train.bootstrap())
    prepare(dest)
    env = os.environ | {"PYTHONPATH": str(dest)}
    for name in args.only or plan:
        for cmd in plan[name]:
            if finished(cmd, dest):
                continue
            (dest / RESULTS / "lr_seeds").mkdir(parents=True, exist_ok=True)
            print(f"[{name}] python {' '.join(cmd)}", flush=True)
            if subprocess.run([python, *cmd], cwd=dest, env=env, check=False).returncode != 0:
                sys.exit(f"step '{name}' failed (see above); run the same command again to resume.")
        write_thresholds(dest / RESULTS)
    print(f"done: results in {dest / RESULTS}")


if __name__ == "__main__":
    main()
