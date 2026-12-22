"""Pull the training curves of every run stored on a git branch (the weights mirror) into one results JSON."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=str(ROOT), help="git repository holding the branch")
    parser.add_argument("--ref", default="origin/models", help="the git ref to read, usually the weights mirror")
    parser.add_argument("--out", default=str(ROOT / "docs" / "experiments" / "results" / "pilot_curves.json"))
    args = parser.parse_args()
    result = extract(Path(args.repo), args.ref)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    for name, entry in result["runs"].items():
        state = "complete" if entry["completed"] else "incomplete"
        print(f"{name}: step {entry['final_step']} ({state}), {len(entry['train_loss']['loss'])} loss points written to {out}")


if __name__ == "__main__":
    main()
