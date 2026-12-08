"""Grid over the per-modality scale factors: each modality is trained alone for a few steps and its curves are compared.

For every (modality, factor) a short run of scripts/learning_curves.py trains the model on 8 real rows of that modality only and
measures the plain cross-entropy on those windows and on 8 other rows every few steps. The table gives, per factor, the tokens per
row, the start and end cross-entropy (train and unseen), the drop and the steps needed to reach half of that drop. Cross-entropy per
token is not comparable across factors that change the number of tokens and the resolution kept: read the rows as "does this
modality learn at this factor", not as a ranking by loss.

Usage: python scripts/modality_scale_grid.py run|table|plot [--budget-s N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import learning_curves as lc

RESULTS = ROOT / "docs" / "experiments" / "results" / "scale_grid"
GRID = {"image_caption": (1, 2, 4), "video_caption": (2, 4, 8), "control": (4, 8, 16)}
MIN_DROP = 0.05  # nats: below this a modality is reported as not moving


def jobs() -> list[tuple[str, int]]:
    return [(m, f) for m, factors in GRID.items() for f in factors]


def job_args(modality: str, factor: int, opts) -> argparse.Namespace:
    return argparse.Namespace(
        command="run", source=opts.source, spec=opts.spec, config=opts.config, rows=8, steps=opts.steps, batch_size=opts.batch_size,
        lr=opts.lr, seed=0, eval_every=opts.eval_every, eval_batches=16, ckpt_every=10, budget_s=opts.budget_s, stop_after=None,
        work=str(Path(opts.work) / f"{modality}_{factor}"), out=str(RESULTS / f"{modality}_{factor}.json"), data=None,
        modality=modality, scale_factors=json.dumps({modality: factor}),
    )  # fmt: skip


def steps_to_half_drop(steps: list[int], values: list[float]) -> int | None:
    """First evaluated step at which the cross-entropy has fallen by half of its final drop (None if it never moves)."""
    drop = values[0] - values[-1]
    if drop < MIN_DROP:
        return None
    return next(step for step, value in zip(steps, values, strict=True) if values[0] - value >= 0.5 * drop)


def summarize(result: dict, modality: str, factor: int) -> dict:
    log = result["log"]
    steps = [r["step"] for r in log]
    key = {
        "image_caption": "IMAGE",
        "video_caption": "VIDEO",
        "control": "CONTROL",
        "audio_caption": "AUDIO",
        "lidar": "LIDAR",
    }[modality]
    series = {split: [r["ce"][split]["by_modality"][key] for r in log] for split in ("train", "heldout")}
    rows = result["train_rows"]
    return {
        "modality": modality, "factor": factor, "rows": rows, "windows": result["windows"]["train"],
        "tokens_per_row": result["train_tokens"] / rows, "steps": steps[-1],
        "train": {"start": series["train"][0], "end": series["train"][-1], "half_step": steps_to_half_drop(steps, series["train"])},
        "unseen": {"start": series["heldout"][0], "end": series["heldout"][-1], "half_step": steps_to_half_drop(steps, series["heldout"])},
        "curves": {"steps": steps, **series},
    }  # fmt: skip


def load_summaries() -> list[dict]:
    out = []
    for modality, factor in jobs():
        path = RESULTS / f"{modality}_{factor}.json"
        if path.exists() and (result := json.loads(path.read_text()))["complete"]:
            out.append(summarize(result, modality, factor))
    return out


def run_grid(opts) -> None:
    import time

    start = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    for modality, factor in jobs():
        path = RESULTS / f"{modality}_{factor}.json"
        if path.exists() and json.loads(path.read_text())["complete"]:
            continue
        remaining = opts.budget_s - (time.time() - start)
        if remaining < 60:
            print("budget reached; rerun the same command to continue")
            return
        opts.budget_s_job = remaining
        args = job_args(modality, factor, opts)
        args.budget_s = remaining
        result = lc.run(args)
        print(
            f"{modality} factor {factor}: step {result['step']}/{opts.steps}{'' if result['complete'] else ' (budget reached)'}",
            flush=True,
        )
        if not result["complete"]:
            return
    print("grid complete")


def _fmt(value: int | None) -> str:
    return "none" if value is None else str(value)


def table_markdown(summaries: list[dict]) -> str:
    lines = [
        "| Modality | Factor | Tokens/row | Train CE start -> end | Unseen CE start -> end | Steps to half the train drop |",
        "|---|---:|---:|---|---|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| {s['modality']} | {s['factor']} | {s['tokens_per_row']:.0f} | {s['train']['start']:.2f} -> {s['train']['end']:.2f} "
            f"| {s['unseen']['start']:.2f} -> {s['unseen']['end']:.2f} | {_fmt(s['train']['half_step'])} |"
        )
    return "\n".join(lines)


def table_latex(summaries: list[dict]) -> str:
    names = {"image_caption": "Image", "video_caption": "Video", "control": "Control"}
    rows = [
        f"{names[s['modality']]} & {s['factor']} & {s['tokens_per_row']:.0f} & {s['train']['start']:.2f} $\\to$ {s['train']['end']:.2f} "
        f"& {s['unseen']['start']:.2f} $\\to$ {s['unseen']['end']:.2f} & {_fmt(s['train']['half_step'])} \\\\"
        for s in summaries
    ]
    return "\n".join(rows)


def plot(summaries: list[dict], out_path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(GRID), figsize=(11, 3.0), sharey=True)
    palette = ["#1b9e77", "#d95f02", "#7570b3"]
    for ax, (modality, factors) in zip(axes, GRID.items(), strict=True):
        for color, factor in zip(palette, factors, strict=True):
            match = [s for s in summaries if s["modality"] == modality and s["factor"] == factor]
            if match:
                c = match[0]["curves"]
                ax.plot(c["steps"], c["train"], color=color, linewidth=1.5, label=f"factor {factor}")
                ax.plot(c["steps"], c["heldout"], color=color, linewidth=1.0, linestyle="--")
        ax.axhline(5.67, color="grey", linewidth=0.8, linestyle=":")
        ax.set_title(modality.replace("_caption", ""), fontsize=9)
        ax.set_xlabel("optimizer step")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, frameon=False)
    axes[0].set_ylabel("plain cross-entropy (nats)")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "table", "plot"])
    parser.add_argument("--source", choices=["synthetic", "hf"], default="hf")
    parser.add_argument("--spec", default=str(ROOT / "configs" / "pretrain_real.yaml"))
    parser.add_argument("--config", default=str(ROOT / "configs" / "pretrain_real.yaml"))
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.008)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--budget-s", type=float, default=270)
    parser.add_argument("--work", default="/tmp/scale_grid")
    parser.add_argument("--out", default=str(ROOT / "docs" / "paper" / "fig_scale_grid.pdf"))
    opts = parser.parse_args()
    if opts.command == "run":
        run_grid(opts)
        return
    summaries = load_summaries()
    if opts.command == "plot":
        plot(summaries, opts.out)
        return
    (ROOT / "docs" / "experiments" / "results" / "scale_grid_summary.json").write_text(json.dumps(summaries, indent=1))
    print(table_markdown(summaries))


if __name__ == "__main__":
    main()
