"""Heatmaps for the paper: real-row learning curves, and the one-example grids (full and equal length)."""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
RES = ROOT / "docs" / "experiments" / "results"
ORDER = ["image_caption", "video_caption", "lidar", "audio_caption", "control"]
KEY = {
    "image_caption": "IMAGE",
    "video_caption": "VIDEO",
    "lidar": "LIDAR",
    "audio_caption": "AUDIO",
    "control": "CONTROL",
}
LABEL = {
    "image_caption": "Image",
    "video_caption": "Video",
    "lidar": "Lidar",
    "audio_caption": "Audio",
    "control": "Control",
}


def curve_matrix(log: list[dict], split: str, names: list[str]) -> tuple[np.ndarray, list[int]]:
    """Rows: modalities, columns: evaluation steps; NaN where a modality is not measured."""
    mat = np.full((len(names), len(log)), np.nan)
    for j, rec in enumerate(log):
        for i, name in enumerate(names):
            value = rec["ce"][split]["by_modality"].get(name)
            if value is not None:
                mat[i, j] = value
    return mat, [rec["step"] for rec in log]


def grid_rows(paths: list[str]) -> list[tuple[str, np.ndarray]]:
    """One (label, CE curve) per run of the one-example grid, ordered by modality then factor."""
    runs = []
    for path in paths:
        run = json.loads(Path(path).read_text())
        name = Path(path).name
        modality = next((m for m in ORDER if name.startswith(m)), None)
        if modality is None or not run.get("complete"):
            continue
        factor = int(run["scale"][modality])
        curve = np.array([r["ce"]["train"]["by_modality"][KEY[modality]] for r in run["log"]])
        runs.append((ORDER.index(modality), factor, f"{LABEL[modality]} {factor}", curve))
    return [(label, curve) for _, _, label, curve in sorted(runs, key=lambda r: (r[0], r[1]))]


def plot_curves(data_path: Path, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    log = json.loads(data_path.read_text())["log"]
    names = ["TEXT", "IMAGE", "VIDEO", "AUDIO", "LIDAR", "CONTROL"]
    chance = math.log(290)
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), sharey=True)
    for ax, (split, title) in zip(axes, (("train", "training windows"), ("heldout", "unseen rows")), strict=True):
        mat, steps = curve_matrix(log, split, names)
        image = ax.imshow(mat - chance, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(0, -2.5, 2.5))
        ax.set_xticks(range(0, len(steps), 4), [steps[k] for k in range(0, len(steps), 4)])
        ax.set_yticks(range(len(names)), [n.lower() for n in names])
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("optimizer step")
        for i in range(len(names)):
            dark = abs(mat[i, -1] - chance) > 1.4
            ax.text(
                len(steps) - 1,
                i,
                f"{mat[i, -1]:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if dark else "black",
            )
    fig.colorbar(image, ax=axes, label="cross-entropy minus ln 290 (blue: below untrained)", shrink=0.9)
    fig.savefig(out_path, bbox_inches="tight")


def plot_grid(full: list, equal: list, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    fig, axes = plt.subplots(1, 2, figsize=(10, 6.2), sharey=True)
    labels = [label for label, _ in equal]
    for ax, rows, title in ((axes[0], full, "full example"), (axes[1], equal, "equal length")):
        by_label = dict(rows)
        mat = np.full((len(labels), 11), np.nan)
        for i, label in enumerate(labels):
            if label in by_label:
                mat[i, : len(by_label[label])] = by_label[label]
        image = ax.imshow(mat, aspect="auto", cmap="viridis_r", norm=LogNorm(0.01, 6.0))
        ax.set_xticks(range(0, 11, 2), [30 * k for k in range(0, 11, 2)])
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("optimizer step")
        for i in range(len(labels)):
            if not np.isnan(mat[i, -1]):
                ax.text(
                    10,
                    i,
                    f"{mat[i, -1]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="black" if mat[i, -1] < 0.3 else "white",
                )
        for k in range(1, len(labels)):
            if labels[k].split()[0] != labels[k - 1].split()[0]:
                ax.axhline(k - 0.5, color="white", linewidth=1.5)
    axes[0].set_yticks(range(len(labels)), labels, fontsize=7)
    fig.colorbar(image, ax=axes, label="cross-entropy on the example (nats, log scale)", shrink=0.8)
    fig.savefig(out_path, bbox_inches="tight")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default=str(ROOT / "docs" / "paper"))
    opts = p.parse_args(argv)
    out = Path(opts.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plot_curves(RES / "learning_curves_real.json", out / "fig_curves_heatmap.pdf")
    over = RES / "overfit"
    full = grid_rows(
        sorted(
            glob.glob(str(over / "scale" / "*_s0_n300.json")) + glob.glob(str(over / "scale_extra" / "*_s0_n300.json"))
        )
    )
    equal = grid_rows(sorted(glob.glob(str(over / "scale_equal" / "*_s0_n300.json"))))
    plot_grid(full, equal, out / "fig_overfit_heatmap.pdf")


if __name__ == "__main__":
    main()
