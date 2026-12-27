"""Summarize learning_curves JSONs: final CE vs unigram floor, seed spread, tail slope."""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

MODALITIES = ("TEXT", "IMAGE", "VIDEO", "AUDIO", "LIDAR", "CONTROL")


def value(record: dict, split: str, name: str) -> float | None:
    """Plain CE of one evaluation record, or None when missing."""
    block = record.get("ce", {}).get(split, {})
    return block["all"] if name == "ALL" else block.get("by_modality", {}).get(name)


def tail_slope(log: list[dict], split: str, name: str, window: int) -> float | None:
    """Slope in nats/100 steps over the last `window` evaluations of a run."""
    if len(log) < 2:
        return None
    recs = log[-window:]
    xs = [float(r["step"]) for r in recs]
    ys = [value(r, split, name) for r in recs]
    if any(y is None for y in ys) or len(set(xs)) < 2:
        return None
    mx, my = st.mean(xs), st.mean(ys)
    denominator = sum((x - mx) ** 2 for x in xs)
    if denominator == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / denominator * 100


def summarize(paths: list[str], window: int = 3) -> dict:
    """Mean and spread at the last step per split/modality, train floor, heldout-train gap."""
    runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    if len(runs) < 2:
        raise ValueError("summarize expects at least two runs")
    schedules = {tuple(r["step"] for r in run["log"]) for run in runs}
    if len(schedules) != 1:
        raise ValueError("runs have different evaluation steps")
    out = {"steps": [r["step"] for r in runs[0]["log"]], "splits": {}}
    for split in ("train", "heldout"):
        entry_name = {}
        for name in ("ALL", *MODALITIES):
            lasts = [value(run["log"][-1], split, name) for run in runs]
            if any(x is None for x in lasts):
                continue
            floors = [run.get("unigram_floor", {}).get(name) for run in runs]
            entry_name[name] = {
                "last": lasts,
                "mean": st.mean(lasts),
                "min": min(lasts),
                "max": max(lasts),
                "floor_mean": st.mean(floors) if all(f is not None for f in floors) else None,
                "slopes": [tail_slope(run["log"], split, name, window) for run in runs],
            }
        out["splits"][split] = entry_name
    gaps = {}
    for name in out["splits"]["heldout"]:
        train_last = out["splits"]["train"].get(name, {}).get("last")
        if train_last:
            gaps[name] = [h - t for h, t in zip(out["splits"]["heldout"][name]["last"], train_last, strict=True)]
    out["gap_heldout_minus_train_last"] = gaps
    return out


def format_summary(summary: dict) -> str:
    """Compact console text: one line per split/modality."""
    lines = [f"steps {summary['steps'][0]}..{summary['steps'][-1]} ({len(summary['steps'])} evals)"]
    for split, entries in summary["splits"].items():
        lines.append(f"-- {split} --")
        for name, entry in entries.items():
            floor = f" floor {entry['floor_mean']:.2f}" if entry["floor_mean"] is not None else ""
            slopes = " ".join(f"{v:+.3f}" for v in entry["slopes"] if v is not None)
            lines.append(
                f"{name:8} mean {entry['mean']:5.2f} [{entry['min']:.2f}-{entry['max']:.2f}] "
                f"spread {entry['max'] - entry['min']:.2f}{floor} slope/100: {slopes}"
            )
    for name, gaps in summary["gap_heldout_minus_train_last"].items():
        if gaps:
            lines.append(f"gap {name:8} " + " ".join(f"{g:+.2f}" for g in gaps) + " (heldout - train, last step)")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="learning_curves JSONs (at least two runs)")
    parser.add_argument("--window", type=int, default=3, help="evaluations used for the tail slope")
    args = parser.parse_args()
    print(format_summary(summarize(args.paths, args.window)))


if __name__ == "__main__":
    main()
