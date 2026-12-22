"""Convergence speed of the one-example grids, read on the saved curves; source of the paper's speed table."""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from exploration.curves import convergence_table, load_runs
from exploration.modalities import LABEL, ORDER

OVERFIT = ROOT / "docs" / "experiments" / "results" / "overfit"
TABLE = ROOT / "docs" / "paper" / "tables" / "overfit_speed.tex"
WIDTH = 6


def _cell(factor: int, speed: dict) -> str:
    half, tenth = ("--" if speed[k] is None else str(speed[k]) for k in ("half", "tenth"))
    return f"{factor}: {half}/{tenth}"


def speed_tabular(table: dict) -> str:
    """Complete tabular of the speed table, as included by the paper: steps to one half / one tenth."""
    head = (
        "\\begin{tabular}{lrrrrrr}\n\\toprule\n"
        "Modality & \\multicolumn{6}{c}{Factor: steps to $1/2$ / steps to $1/10$ of the starting cross-entropy (equal length)} \\\\\n"
        "\\midrule\n"
    )
    rows = []
    for modality in (m for m in ORDER if m in table):
        cells = [_cell(f, table[modality][f]) for f in sorted(table[modality])]
        rows.append(f"{LABEL[modality]} & " + " & ".join(cells + [""] * (WIDTH - len(cells))) + " \\\\\n")
    return head + "".join(rows) + "\\bottomrule\n\\end{tabular}\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", default="scale_equal")
    p.add_argument("--table", default=str(TABLE))
    opts = p.parse_args(argv)
    runs = load_runs(sorted(glob.glob(str(OVERFIT / opts.stage / "*_s0_n300.json"))))
    table = convergence_table(runs)
    (OVERFIT / f"convergence_{opts.stage}.json").write_text(json.dumps(table, indent=1))
    Path(opts.table).write_text(speed_tabular(table))


if __name__ == "__main__":
    main()
