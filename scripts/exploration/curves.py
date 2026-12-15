"""Analysis of saved learning curves: matrices for heatmaps and convergence speed; no plotting, no training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .modalities import KEY, LABEL, ORDER


def curve_matrix(log: list[dict], split: str, names: list[str]) -> tuple[np.ndarray, list[int]]:
    """Rows: modalities, columns: evaluation steps; NaN where a modality is not measured."""
    mat = np.full((len(names), len(log)), np.nan)
    for j, rec in enumerate(log):
        for i, name in enumerate(names):
            value = rec["ce"][split]["by_modality"].get(name)
            if value is not None:
                mat[i, j] = value
    return mat, [rec["step"] for rec in log]


def load_runs(paths: list[str]) -> list[dict]:
    """Completed one-example runs as {modality, factor, label, steps, ce}, ordered by modality then factor."""
    runs = []
    for path in paths:
        run = json.loads(Path(path).read_text())
        modality = next((m for m in ORDER if Path(path).name.startswith(m)), None)
        if modality is None or not run.get("complete"):
            continue
        factor = int(run["scale"][modality])
        runs.append(
            {
                "modality": modality,
                "factor": factor,
                "label": f"{LABEL[modality]} {factor}",
                "steps": [r["step"] for r in run["log"]],
                "ce": np.array([r["ce"]["train"]["by_modality"][KEY[modality]] for r in run["log"]]),
            }
        )
    return sorted(runs, key=lambda r: (ORDER.index(r["modality"]), r["factor"]))


def steps_to_fraction(steps: list[int], ce: np.ndarray, fraction: float) -> int | None:
    """First evaluated step at which the cross-entropy is at most `fraction` of its first value, or None."""
    hit = np.nonzero(ce <= fraction * ce[0])[0]
    return int(steps[hit[0]]) if len(hit) else None


def convergence_table(runs: list[dict]) -> dict[str, dict[int, dict[str, int | None]]]:
    """Per modality and factor: steps to one half and one tenth of the starting cross-entropy."""
    table: dict[str, dict[int, dict[str, int | None]]] = {}
    for run in runs:
        table.setdefault(run["modality"], {})[run["factor"]] = {
            "half": steps_to_fraction(run["steps"], run["ce"], 0.5),
            "tenth": steps_to_fraction(run["steps"], run["ce"], 0.1),
        }
    return table
