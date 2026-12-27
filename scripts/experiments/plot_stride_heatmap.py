"""Heatmaps of the stride sweep: CE of each modality and patch size P along training, averaged over the seeds.

Usage: python scripts/experiments/plot_stride_heatmap.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

RESULTS = Path(__file__).parents[2] / "docs" / "experiments" / "results" / "stride_sweep"
MODALITIES = ("text", "image_caption", "video_caption", "lidar", "audio_caption")
STRIDES = (3, 5, 9, 16, 25)


def curves(modality: str, stride: int, split: str) -> list[list[float]]:
    out = []
    for path in sorted(RESULTS.glob(f"{modality}_p{stride}_seed*.json")):
        run = json.loads(path.read_text())
        if not run["complete"] or run["step"] < 600:
            continue
        key = next((k for k in run["unigram_floor"] if k != "TEXT"), "TEXT")
        out.append([r["ce"][split]["by_modality"][key] for r in run["log"]])
    return out


def main() -> None:
    cmap = plt.get_cmap("viridis_r").with_extremes(bad="lightgrey")
    for split, name in (("train", "memorized row"), ("heldout", "unseen row")):
        fig, ax = plt.subplots(figsize=(7, 9), layout="constrained")
        rows, labels = [], []
        for modality in MODALITIES:
            for stride in STRIDES:
                runs = curves(modality, stride, split)
                rows.append(np.mean(runs, axis=0) if runs else np.full(31, np.nan))
                labels.append(f"{modality} P={stride} (n={len(runs)})")
        image = ax.imshow(np.array(rows), aspect="auto", cmap=cmap, norm=LogNorm(1.0, 10.0))
        for i, row in enumerate(rows):
            if not np.isnan(row[-1]):
                ax.text(30, i, f"{row[-1]:.1f}", ha="center", va="center", fontsize=6, color="white")
        for k in range(5, len(rows), 5):
            ax.axhline(k - 0.5, color="white", linewidth=3)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        ax.set_xticks(range(0, 31, 5), [20 * k for k in range(0, 31, 5)])
        ax.set_xlabel("optimizer step")
        ax.set_title(f"Stride sweep, CE on the {name} (grey: not run)")
        fig.colorbar(image, ax=ax, label="cross-entropy (nats, log scale)", shrink=0.6)
        fig.savefig(RESULTS / f"heatmap_{split}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
