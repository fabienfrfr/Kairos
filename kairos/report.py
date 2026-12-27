"""Packs the logs of a pretraining run into one small zip: what to send to put real numbers in the paper.

Reads <run_dir>/metrics.jsonl (written during training, complete after a crash and a resume) and writes next to it
report_<name>.zip with: summary.json (configuration, data, throughput, final losses, floors), steps.csv (loss, lr, tokens per step),
evals.csv (plain cross-entropy by modality on training windows and on unseen rows), curves.png, and the raw metrics.jsonl.
"""

from __future__ import annotations

import csv
import io
import json
import platform
import statistics
import zipfile
from pathlib import Path

from .metrics import last_record_per_step, read_metrics


def _evals(records: list[dict]) -> list[dict]:
    latest = {r["step"]: r for r in records if r.get("event") == "eval"}
    return [latest[s] for s in sorted(latest)]


def summarize(records: list[dict]) -> dict:
    """Numbers for the paper from the records of one run, resumed or not."""
    steps = last_record_per_step(records)
    starts = [r for r in records if r.get("event") == "start"]
    ends = [r for r in records if r.get("event") == "end"]
    if not steps or not starts:
        raise ValueError("no training step in the metrics file: the run did not get past its first step")
    first = starts[0]
    evals = _evals(records)
    seconds = sum(e.get("seconds", 0.0) for e in ends)
    window = [s["loss"] for s in steps[-50:]]
    last_eval = evals[-1] if evals else None
    return {
        "name": first.get("train_config", {}).get("run_dir", "").rsplit("/", 1)[-1],
        "steps": steps[-1]["step"],
        "launches": len(starts),
        "resumes": sum(1 for s in starts if s.get("resumed")),
        "completed": bool(ends) and bool(ends[-1].get("completed")),
        "total_steps_planned": first.get("total_steps"),
        "steps_per_epoch": first.get("steps_per_epoch"),
        "windows": first.get("windows"),
        "eval_windows": first.get("eval_windows"),
        "batch_size": first.get("batch_size"),
        "max_len": first.get("max_len"),
        "parameters": first.get("parameters"),
        "train_seconds": seconds,
        "tokens_total": steps[-1]["tokens"],
        "tokens_per_second": steps[-1]["tokens"] / seconds if seconds and len(ends) == len(starts) else None,
        "first_loss": steps[0]["loss"],
        "last_loss_mean_50": statistics.fmean(window),
        "best_step_loss": min(s["loss"] for s in steps),
        "unigram_floors": first.get("unigram_floors"),
        "last_eval": last_eval,
        "gpu_peak_mb": max((e.get("gpu_peak_mb", 0.0) for e in evals), default=None),
        "python": platform.python_version(),
        "train_config": first.get("train_config"),
    }


def _csv(rows: list[dict], columns: list[str]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def eval_rows(evals: list[dict]) -> tuple[list[dict], list[str]]:
    modalities = sorted(
        {m for e in evals for split in (e.get("plain_ce") or {}).values() for m in split["by_modality"]}
    )
    rows = []
    for e in evals:
        row = {"step": e["step"], "eval_loss": e.get("eval_loss"), "gpu_peak_mb": e.get("gpu_peak_mb")}
        for split, value in (e.get("plain_ce") or {}).items():
            row[f"{split}_all"] = value["all"]
            for m in modalities:
                row[f"{split}_{m}"] = value["by_modality"].get(m)
        rows.append(row)
    columns = ["step", "eval_loss", "gpu_peak_mb"] + [
        f"{s}_{m}" for s in ("train", "heldout") for m in ("all", *modalities)
    ]
    return rows, columns


def plot(records: list[dict], summary: dict, path: Path) -> bool:
    """Training loss and plain CE by modality against the step, with the unigram floors; False without matplotlib."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})
    steps, evals = last_record_per_step(records), _evals(records)
    rows, _ = eval_rows(evals)
    modalities = sorted(
        {m for e in evals for split in (e.get("plain_ce") or {}).values() for m in split["by_modality"]}
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    axes[0].plot([s["step"] for s in steps], [s["loss"] for s in steps], linewidth=0.6)
    axes[0].set_title("training loss")
    axes[0].set_xlabel("step")
    for m in modalities:
        line = axes[1].plot([r["step"] for r in rows], [r.get(f"heldout_{m}") for r in rows], label=m.lower())[0]
        floor = (summary.get("unigram_floors") or {}).get(m)
        if floor:
            axes[1].axhline(floor["floor"], color=line.get_color(), linestyle=":", linewidth=0.7)
    axes[1].set_title("plain CE on unseen rows (dotted: unigram floor)")
    axes[1].set_xlabel("step")
    axes[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def build_report(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    metrics = run_dir / "metrics.jsonl"
    if not metrics.exists():
        raise ValueError(f"{metrics} does not exist: train first (python train.py), the log is written while it runs")
    records = read_metrics(metrics)
    summary = summarize(records)
    name = run_dir.name
    out = run_dir / f"report_{name}.zip"
    evals = _evals(records)
    rows, columns = eval_rows(evals)
    steps = last_record_per_step(records)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("summary.json", json.dumps(summary, indent=1, default=str))
        z.writestr("steps.csv", _csv(steps, ["step", "epoch", "loss", "lr", "tokens", "mask_p_max"]))
        z.writestr("evals.csv", _csv(rows, columns))
        z.write(metrics, "metrics.jsonl")
        if (run_dir / "launch.json").exists():
            z.write(run_dir / "launch.json", "launch.json")
        png = run_dir / "curves.png"
        if plot(records, summary, png):
            z.write(png, "curves.png")
    return out
