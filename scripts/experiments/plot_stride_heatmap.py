"""Heatmap of the patch-size sweep (corrected model): CE by modality and patch size along training, seed means.

Usage: python scripts/experiments/plot_stride_heatmap.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from heatmap_style import LOSS_CMAP, OVERFIT_SCALE, STRIDE_SCALE, STRIDE_TICKS, log_norm

ROOT = Path(__file__).parents[2]
RESULTS = ROOT / "docs" / "experiments" / "results" / "stride_sweep" / "fixed"
MODALITIES = {"text": "Text", "image_caption": "Image", "video_caption": "Video", "lidar": "Lidar", "audio_caption": "Audio"}
STRIDES = (3, 5, 9, 16, 25)


def curves(modality: str, stride: int, split: str) -> np.ndarray:
    """Seed-mean CE of the modality of interest at each evaluation step."""
    out = []
    for path in sorted(RESULTS.glob(f"{modality}_p{stride}_seed*.json")):
        run = json.loads(path.read_text())
        key = next((k for k in run["unigram_floor"] if k != "TEXT"), "TEXT")
        out.append([r["ce"][split]["by_modality"][key] for r in run["log"]])
    return np.mean(out, axis=0)


def train_loss(modality: str, stride: int) -> tuple[np.ndarray, float]:
    """Seed-mean training loss (masks of the training range) in 20-step bins, and its mean over the last 100 steps."""
    runs = [json.loads(p.read_text())["step_loss"] for p in sorted(RESULTS.glob(f"{modality}_p{stride}_seed*.json"))]
    loss = np.mean(runs, axis=0)
    bins = [loss[0], *(loss[k : k + 20].mean() for k in range(0, len(loss), 20))]
    return np.array(bins), float(loss[-100:].mean())


def main() -> None:
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 4.4), sharey=True, layout="constrained")
    pairs = [train_loss(m, s) for m in MODALITIES for s in STRIDES]
    mats = [np.array([b for b, _ in pairs])]
    mats += [np.array([curves(m, s, split) for m in MODALITIES for s in STRIDES]) for split in ("train", "heldout")]
    titles = ("(a) training loss, p ≤ 0.3", "(b) same row, p ~ U(0,1)", "(c) unseen row, p ~ U(0,1)")
    norms = [log_norm(*OVERFIT_SCALE), log_norm(*STRIDE_SCALE), log_norm(*STRIDE_SCALE)]
    images = []
    for k, (ax, mat, norm, title) in enumerate(zip(axes, mats, norms, titles, strict=True)):
        images.append(ax.imshow(mat, aspect="auto", cmap=LOSS_CMAP, norm=norm))
        last = mat.shape[1] - 1
        finals = [f for _, f in pairs] if k == 0 else mat[:, -1]
        for i, value in enumerate(finals):
            strong = value < 0.05 or value > 3 if k == 0 else value < 2 or value > 8
            text = f"{value:.2f}" if k == 0 else f"{value:.1f}"
            ax.text(last, i, text, ha="right", va="center", fontsize=5.5, color="white" if strong else "black")
        for row in range(5, len(mat), 5):
            ax.axhline(row - 0.5, color="black", linewidth=0.8)
        ax.set_xticks(range(0, last + 1, 10), [20 * n for n in range(0, last + 1, 10)])
        ax.set_xlabel("optimizer step")
        ax.set_title(title, loc="left", fontsize=7)
        ax.tick_params(length=0)
    axes[0].set_yticks(range(25), [f"{name} P={s}" for name in MODALITIES.values() for s in STRIDES], fontsize=6)
    for image, ax, ticks, label in (
        (images[0], axes[0], [0.01, 0.1, 0.5, 2, 8], "training loss (log)"),
        (images[1], list(axes[1:]), STRIDE_TICKS, "cross-entropy (log; grey: uniform guess)"),
    ):
        fig.colorbar(image, ax=ax, orientation="horizontal", aspect=30, ticks=ticks, format="%g", label=label)
    fig.savefig(ROOT / "docs" / "paper" / "fig_stride_sweep.pdf")


if __name__ == "__main__":
    main()
