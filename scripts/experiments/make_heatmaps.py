"""Heatmap of the one-example grids for the paper: full example against equal length, per modality and factor."""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from exploration.curves import load_runs
from exploration.style import RC
from heatmap_style import LOSS_CMAP, OVERFIT_SCALE, OVERFIT_TICKS, log_norm

OVERFIT = ROOT / "docs" / "experiments" / "results" / "overfit"
FULL_STAGES = ("scale",)
# Total parameters of the conv8 model used by the paper; the grids also hold patch-codec runs.
CONV8_PARAMS = 4_074_288


def run_paths(stages: tuple[str, ...]) -> list[str]:
    """Seed-0 runs of 300 steps saved by the given stages of `make overfit`."""
    found = (p for s in stages for p in glob.glob(str(OVERFIT / s / "*_s0_n300.json")))
    return sorted(p for p in found if json.loads(Path(p).read_text())["params"]["total"] == CONV8_PARAMS)


def grid_matrix(runs: list[dict], labels: list[str], width: int = 11) -> np.ndarray:
    """One row per label, one column per evaluation step; NaN where the run is missing."""
    by_label = {r["label"]: r["ce"] for r in runs}
    mat = np.full((len(labels), width), np.nan)
    for i, label in enumerate(labels):
        if label in by_label:
            mat[i, : len(by_label[label])] = by_label[label]
    return mat


def plot_grid(full: list[dict], equal: list[dict], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({**RC, "axes.grid": False})

    norm = log_norm(*OVERFIT_SCALE)
    labels = [r["label"] for r in equal]
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 4.4), sharey=True, layout="constrained")
    titles = ("(a) full example", "(b) cropped to equal length")
    for ax, runs, title in zip(axes, (full, equal), titles, strict=True):
        mat = grid_matrix(runs, labels)
        image = ax.imshow(mat, aspect="auto", cmap=LOSS_CMAP, norm=norm)
        ax.set_xticks(range(0, 11, 5), [30 * k for k in range(0, 11, 5)])
        ax.set_title(title, loc="left")
        ax.set_xlabel("optimizer step")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        for i in range(len(labels)):
            if not np.isnan(mat[i, -1]):
                ink = "white" if mat[i, -1] < 0.05 or mat[i, -1] > 3 else "black"
                ax.text(10, i, f"{mat[i, -1]:.2f}", ha="center", va="center", fontsize=6, color=ink)
        for k in range(1, len(labels)):
            if labels[k].split()[0] != labels[k - 1].split()[0]:
                ax.axhline(k - 0.5, color="black", linewidth=0.8)
    axes[0].set_yticks(range(len(labels)), [label.replace(" ", " ×") for label in labels], fontsize=6.5)
    bar = fig.colorbar(image, ax=axes, orientation="horizontal", shrink=0.8, aspect=40, ticks=OVERFIT_TICKS, format="%g")
    bar.set_label("cross-entropy (nats, log scale; blue: below the 0.5 memorization threshold)")
    fig.savefig(out_path)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default=str(ROOT / "docs" / "paper"))
    opts = p.parse_args(argv)
    out = Path(opts.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plot_grid(
        load_runs(run_paths(FULL_STAGES)), load_runs(run_paths(("scale_equal",))), out / "fig_overfit_heatmap.pdf"
    )


if __name__ == "__main__":
    main()
