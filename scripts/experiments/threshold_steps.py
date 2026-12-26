"""First step at which each per-step loss curve goes below each threshold, for every `curves/` folder given.

Usage: python scripts/experiments/threshold_steps.py docs/experiments/results docs/experiments/results_fixed
Writes `threshold_steps.json` in each folder (null: never reached).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

THRESHOLDS = (1.0, 0.5, 0.1, 0.05, 0.01)


def first_steps(curve: list[float]) -> dict[str, int | None]:
    return {str(t): next((step for step, loss in enumerate(curve, 1) if loss < t), None) for t in THRESHOLDS}


def main() -> None:
    for folder in map(Path, sys.argv[1:]):
        table = {p.stem: first_steps(json.loads(p.read_text())) for p in sorted((folder / "curves").glob("*.json"))}
        (folder / "threshold_steps.json").write_text(json.dumps(table, indent=1) + "\n")
        print(f"{folder}: {len(table)} curves")


if __name__ == "__main__":
    main()
