"""Pull the training curves of every run stored on a git branch (the weights mirror) into one results JSON, and plot them."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[2]
RUNS_FOLDER = "checkpoints/kairos-multimodal"
CONFIG_KEYS = ("lr", "warmup_frac", "epochs", "mae_epochs", "transition_epochs", "diffusion_epochs")


def git_output(repo: Path, args: list[str]) -> str | None:
    """stdout of one git invocation in `repo`, or None when it fails."""
    result = subprocess.run(
        ["git", "-C", str(repo), *args], check=False, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    return result.stdout if result.returncode == 0 else None


def branch_file(repo: Path, ref: str, path: str) -> dict | None:
    """JSON blob `<path>` at `<ref>`, or None when it does not exist."""
    text = git_output(repo, ["show", f"{ref}:{path}"])
    if text is None:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def config_subset(config: dict | None) -> dict:
    """The few training knobs worth comparing across runs; missing keys are dropped."""
    if config is None:
        return {}
    train = config.get("train_config") or {}
    flat = {key: train.get(key) for key in CONFIG_KEYS}
    flat["batch_size"] = (config.get("data_config") or {}).get("batch_size")
    flat["n_routed_experts"] = (config.get("model_config") or {}).get("n_routed_experts")
    return {key: value for key, value in flat.items() if value is not None}


def run_entry(repo: Path, ref: str, name: str) -> dict | None:
    """Curves and metadata of one run folder on `<ref>`, or None when it has no metrics log."""
    prefix = f"{RUNS_FOLDER}/{name}/"
    rows_raw = git_output(repo, ["show", f"{ref}:{prefix}metrics.jsonl"])
    if rows_raw is None:
        return None
    train_step, train_epoch, train_loss, train_lr, evals, ends = [], [], [], [], [], []
    for line in rows_raw.splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        event = row.get("event")
        if event == "step":
            train_step.append(row["step"])
            train_epoch.append(row.get("epoch"))
            train_loss.append(row.get("loss"))
            train_lr.append(row.get("lr"))
        elif event == "eval":
            evals.append({"step": row.get("step"), "eval_loss": row.get("eval_loss"), "plain_ce": row.get("plain_ce")})
        elif event == "end":
            ends.append(row)
    config = branch_file(repo, ref, prefix + "training_config.json")
    launch = branch_file(repo, ref, prefix + "launch.json")
    entry = {
        "completed": bool(ends) and bool(ends[-1].get("completed")),
        "final_step": max(train_step) if train_step else None,
        "config": config_subset(config),
        "train_loss": {"step": train_step, "epoch": train_epoch, "loss": train_loss, "lr": train_lr},
        "eval": evals,
    }
    if launch is not None:
        entry["overrides"] = launch.get("overrides") or []
        entry["gpu"] = launch.get("gpu")
    if ends:
        entry["best_loss"] = ends[-1].get("best_loss")
        entry["seconds"] = ends[-1].get("seconds")
    return entry


def extract(repo: Path, ref: str) -> dict:
    """One JSON object: every run folder of `<ref>` under the runs tree, with its curves."""
    listing = git_output(repo, ["ls-tree", "-d", "--name-only", ref, RUNS_FOLDER + "/"])
    runs = {}
    for line in (listing or "").splitlines():
        name = line.strip().rsplit("/", 1)[-1]  # ls-tree prints paths from the repo root; keep just the run folder
        if not name:
            continue
        entry = run_entry(repo, ref, name)
        if entry is not None:
            runs[name] = entry
    commit = git_output(repo, ["rev-parse", "--short", ref])
    return {"ref": ref, "commit": (commit or "").strip(), "runs": runs}


def ema(values: list[float], alpha: float = 0.1) -> list[float]:
    """Exponentially smoothed curve; the raw line stays behind it, thin."""
    out = []
    value = values[0]
    for v in values:
        value = (1 - alpha) * value + alpha * v
        out.append(value)
    return out


def stage_marks(cfg: dict | None, final_step: int | None) -> list[tuple[int, str]]:
    """Optimizer step of each curriculum switch, derived from the stored epoch plan; empty when single-stage."""
    if not cfg or final_step is None:
        return []
    plan = [
        ("mae", cfg.get("mae_epochs")),
        ("transition", cfg.get("transition_epochs")),
        ("diffusion", cfg.get("diffusion_epochs")),
    ]
    stages = [(label, n) for label, n in plan if isinstance(n, (int, float)) and n > 0]
    total = sum(n for _, n in stages) or cfg.get("epochs") or 0
    marks, seen, prev = [], 0, None
    for label, n in stages:
        if prev is not None:
            marks.append((int(final_step * seen / total), f"{prev} → {label}"))
        seen += n
        prev = label
    return marks


def ce_modality(entry: dict, point: dict, mod: str):
    """Held-out plain CE of one modality at one evaluation point, None when that run never evaluated it."""
    return (((point.get("plain_ce") or {}).get("heldout") or {}).get("by_modality") or {}).get(mod)


def plot(result: dict, out_dir: str) -> list[str]:
    """Train loss, eval loss and held-out CE per modality: one comparison PDF per figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})
    names = sorted(result["runs"])
    if not names:
        return []
    colors = list(plt.get_cmap("tab10").colors)
    outdir = Path(out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []

    # figure 1: train loss per run, raw + smoothed, curriculum switches annotated
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for i, name in enumerate(names):
        entry = result["runs"][name]
        xs, ys = entry["train_loss"]["step"], [v for v in entry["train_loss"]["loss"] if v is not None]
        ax.plot(xs[: len(ys)], ys, color=colors[i], linewidth=0.8, alpha=0.35)
        ax.plot(xs[: len(ys)], ema(ys), color=colors[i], linewidth=1.6, label=name)
        for step, label in stage_marks(entry.get("config"), entry.get("final_step")):
            ax.axvline(step, color="grey", linestyle="--", linewidth=0.7)
            ax.text(
                step, 0.93, label, fontsize=6, color="grey", ha="center", va="top", transform=ax.get_xaxis_transform()
            )
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("loss (stage-dependent for the curriculum run)")
    ax.set_title("train loss", fontsize=9)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    path = str(outdir / "fig_pilot_train_loss.pdf")
    fig.savefig(path)
    paths.append(path)

    # figure 2: eval loss per evaluation point, best point marked
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for i, name in enumerate(names):
        entry = result["runs"][name]
        pts = [(p["step"], p.get("eval_loss")) for p in entry["eval"] if p.get("eval_loss") is not None]
        ax.plot(
            [s for s, _ in pts], [v for _, v in pts], "o--", color=colors[i], linewidth=1.0, markersize=3, label=name
        )
        best = min(pts, key=lambda t: t[1]) if pts else None
        if best:
            ax.plot([best[0]], [best[1]], "o", color=colors[i], markersize=7)
            ax.annotate(
                f"{best[1]:.2f}",
                (best[0], best[1]),
                textcoords="offset points",
                xytext=(0, 9),
                ha="center",
                fontsize=6.5,
            )
        for step, _ in stage_marks(entry.get("config"), entry.get("final_step")):
            ax.axvline(step, color="grey", linestyle="--", linewidth=0.7)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("eval loss (model's own loss)")
    ax.set_title("eval loss per evaluation point", fontsize=9)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    path = str(outdir / "fig_pilot_eval.pdf")
    fig.savefig(path)
    paths.append(path)

    # figure 3: held-out plain CE per modality, one panel per modality
    mods: list[str] = []
    for name in names:
        for point in result["runs"][name]["eval"]:
            for mod in ((point.get("plain_ce") or {}).get("heldout") or {}).get("by_modality", {}):
                if mod not in mods:
                    mods.append(mod)
    ncol = min(3, len(mods)) or 1
    nrow = math.ceil(len(mods) / ncol) if mods else 1
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.9 * nrow), sharex=True)
    flat = axes.ravel().tolist() if hasattr(axes, "ravel") else [axes]  # single- and multi-row layouts alike
    all_ce: list[float] = []  # one common Y scale across panels, so modalities stay visually comparable
    for j, mod in enumerate(mods):
        ax = flat[j]
        ax.set_title(mod.lower(), fontsize=9)
        ax.grid(alpha=0.25)
        for i, name in enumerate(names):
            pairs = [
                (p["step"], ce_modality(result["runs"][name], p, mod))
                for p in result["runs"][name]["eval"]
                if isinstance(ce_modality(result["runs"][name], p, mod), (int, float))
            ]
            all_ce.extend(v for _, v in pairs)
            ax.plot(
                [s for s, _ in pairs],
                [v for _, v in pairs],
                "o-",
                color=colors[i],
                linewidth=1.0,
                markersize=2.5,
                label=name,
            )
        ax.legend(fontsize=6, frameon=False, loc="upper right")
    if all_ce:
        lo, hi = min(all_ce), max(all_ce)
        pad = max(0.25, (hi - lo) * 0.1)
        for ax in flat[: len(mods)]:
            ax.set_ylim(lo - pad, hi + pad)
    for k, ax in enumerate(flat):
        if k >= len(mods):
            ax.set_visible(False)
            continue
        ax.set_xlabel("optimizer step")
    flat[0].set_ylabel("held-out plain CE (nats)")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    path = str(outdir / "fig_pilot_modality_ce.pdf")
    fig.savefig(path)
    paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=str(ROOT), help="git repository holding the branch")
    parser.add_argument("--ref", default="origin/models", help="the git ref to read, usually the weights mirror")
    parser.add_argument("--out", default=str(ROOT / "docs" / "experiments" / "results" / "pilot_curves.json"))
    parser.add_argument("--pdfs", default="", help="folder for fig_pilot_*.pdf (default: ROOT/docs/paper)")
    args = parser.parse_args()
    pdf_dir = args.pdfs or str(ROOT / "docs" / "paper")
    result = extract(Path(args.repo), args.ref)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    for name, entry in result["runs"].items():
        state = "complete" if entry["completed"] else "incomplete"
        print(
            f"{name}: step {entry['final_step']} ({state}), {len(entry['train_loss']['loss'])} loss points written to {out}"
        )
    for path in plot(result, pdf_dir):
        print(f"figure written to {path}")


if __name__ == "__main__":
    main()
