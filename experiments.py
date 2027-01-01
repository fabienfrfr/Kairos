#!/usr/bin/env python3
"""One command for every non-GPU experiment; the sibling of train.py.

    python experiments.py                     run everything, resuming where it stopped (Ctrl-C is safe)
    python experiments.py --only tables memiso
    python experiments.py --list              experiments and their number of runs
    python experiments.py --status            finished runs per experiment

Experiments are grids declared in configs/experiments.yaml: training settings come from the YAML of the pilot and
full runs (train.py), so there is one place to change them. One JSON per run, with the loss of every step, in
docs/experiments/results/grid/. `position` is the one probe that is not a grid. fig:pilots needs train.py (GPU).

The old step names still pass `--only` but do nothing (a hint says where they went): check for them below.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

import train  # same environment bootstrap as the pretraining entry point

ROOT = Path(__file__).resolve().parent
S = "scripts/experiments"
DATA = [f"{S}/check_pretraining_readiness.py", "data", "--source", "hf", "--spec", "configs/pretrain_real.yaml"]
# Old step names, kept valid so that old commands do not fail: they run nothing and print their new place.
DEPRECATED = {
    "report": "the tables are rewritten by `python scripts/experiments/run_grid.py --report` (and after each experiment)",
    "overfit": "the text ablations are grid experiments now: overfit_modality, overfit_scale, overfit_equal, overfit_text_crop",
    "figures": "rendered by `make paper-figs` (scripts/experiments/render_paper_figs.py)",
}


def environment() -> str:
    """The python to run the experiments with: train.py's environment, plus the project's `notebook` extra."""
    python = sys.executable if train.ready() else str(train.bootstrap())
    if subprocess.run([python, "-c", "import matplotlib, tqdm"], capture_output=True, check=False).returncode != 0:
        local = ROOT / ".venv-uv" / ("Scripts/uv.exe" if os.name == "nt" else "bin/uv")
        uv = shutil.which("uv") or (str(local) if local.exists() else None)
        install = [uv, "pip", "install", "--python", python, "--torch-backend=auto"] if uv else [python, "-m", "pip", "install"]  # fmt: skip
        train.sh([*install, "-e", ".[notebook]"], "installing the project's notebook extra")
    return python


def run(python: str, cmd: list[str]) -> None:
    env = os.environ | {"PYTHONPATH": str(ROOT)}
    if subprocess.run([python, *cmd], cwd=ROOT, env=env, check=False).returncode != 0:
        sys.exit(f"{cmd[0]} failed (see above); run the same command again to resume.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", metavar="NAME", help="experiments to run (see --list)")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    python, grid = environment(), f"{S}/run_grid.py"
    if args.list or args.status:
        run(python, [grid, "--list" if args.list else "--dry-run"])
        return
    names = args.only or []
    if names:
        known = set(yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))["experiments"]) | set(DEPRECATED)
        if unknown := sorted(set(names) - known):
            parser.error(f"unknown steps {unknown}; see --list")
        for name in names:
            if name in DEPRECATED:
                print(f"[{name}] no longer run by experiments.py: {DEPRECATED[name]}", flush=True)
    if not names or "data" in names:
        run(python, DATA)
    grids = [n for n in names if n not in ("data", "position") and n not in DEPRECATED]
    if not names or grids:
        run(python, [grid, *grids])
    if not names or "position" in names:
        run(python, [f"{S}/run_position_probe.py"])


if __name__ == "__main__":
    main()
