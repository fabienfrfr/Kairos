"""Ablation of the model changes on the article's 4-scale protocols: all on, all off (v2), one removed at a time.

Two arms split a change into its parts: `rescale_only` (unit-RMS embeddings, no positions) and `untied_plain_head`
(own head weights, without the bias and wider initialization). Memorization follows `tables` (600 steps) and unseen
passages follow `heldout` (1000 steps). Text only.

Usage: python scripts/experiments/run_fix_ablation.py [--budget-s 280] [--report]
Finished runs are skipped and interrupted ones resume; results in docs/experiments/results/fix_ablation.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import time

import yaml
from run_convergence_experiments import OUT, ROOT, SEEDS, command, derive_curve_stats, parse_output

ARMS = {  # name: model settings applied on top of the YAML, where the three fixes are on
    "all_fixes": {},
    "v2_model": {"codec_mixer_residual": False, "absolute_positions": False, "tie_word_embeddings": True},
    "no_residual": {"codec_mixer_residual": False},
    "no_positions": {"absolute_positions": False},
    "rescale_only": {"absolute_positions": False, "embedding_unit_rms": True},
    "tied_head": {"tie_word_embeddings": True},
    "untied_plain_head": {"untied_head_wide_init": False},
}
PROTOCOLS = {"memorize": ("tables", "baseline"), "unseen": ("heldout", "flow_heldout_mdlm_control")}
RESULTS = OUT / "fix_ablation.json"


def load() -> list[dict]:
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else []


def run_one(protocol: str, arm: str, seed: int) -> dict:
    experiment, base = PROTOCOLS[protocol]
    name = f"ablation_{protocol}_{arm}_{seed}"
    config = yaml.safe_load((ROOT / "configs" / "ablations" / f"{base}.yaml").read_text())
    config["model"].update(ARMS[arm])
    path = ROOT / ".work" / "ablation" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config))
    curve = OUT / "curves" / f"{name}.json"
    curve.parent.mkdir(parents=True, exist_ok=True)
    cmd = command(experiment, base, seed)
    cmd[cmd.index("overfit") + 1] = str(path)
    cmd += ["--save-curve", str(curve), "--checkpoint", str(ROOT / ".work" / "ckpt" / f"{name}.pt")]
    env = {**os.environ, "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1")}
    out = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    if out.returncode:
        raise SystemExit(f"{name} failed:\n{out.stderr[-3000:]}")
    values = json.loads(curve.read_text())
    record = {"protocol": protocol, "arm": arm, "seed": seed, "steps": len(values)}
    record.update(parse_output(out.stdout + out.stderr))
    record.update(derive_curve_stats(values))
    record["steps_to_0.1"] = next((i for i, x in enumerate(values, 1) if x <= 0.1), None)
    return record


def report() -> str:
    """Mean and standard deviation over seeds; `n` is how many seeds are done."""

    def cell(values: list) -> str:
        values = [v for v in values if v is not None]
        if not values:
            return "-"
        spread = f" ± {statistics.stdev(values):.2f}" if len(values) > 1 else ""
        return f"{statistics.mean(values):.2f}{spread}"

    lines = [
        "| Model | n | steps to loss 1 | steps to loss 0.1 | train reference CE | unseen CE |",
        "|---|---|---|---|---|---|",
    ]
    rows = load()
    for arm in ARMS:
        mem = [r for r in rows if r["arm"] == arm and r["protocol"] == "memorize"]
        new = [r for r in rows if r["arm"] == arm and r["protocol"] == "unseen"]
        cells = [f"{len(mem)}+{len(new)}", cell([r["steps_to_1"] for r in mem]), cell([r["steps_to_0.1"] for r in mem])]
        cells += [cell([r.get("ref_ce") for r in new]), cell([r.get("heldout_ce") for r in new])]
        lines.append(f"| `{arm}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-s", type=float, default=float("inf"), help="stop starting runs after this time")
    parser.add_argument("--report", action="store_true", help="print and save the table, without training")
    args = parser.parse_args()
    start = time.time()
    done = {(r["protocol"], r["arm"], r["seed"]) for r in load()}
    # one seed of every arm first, so that an early stop still compares all of them
    for seed in [] if args.report else SEEDS:
        for protocol in PROTOCOLS:
            for arm in ARMS:
                if (protocol, arm, seed) in done or time.time() - start > args.budget_s:
                    continue
                record = run_one(protocol, arm, seed)
                RESULTS.write_text("[\n" + ",\n".join(json.dumps(r) for r in [*load(), record]) + "\n]\n")
                print(protocol, arm, seed, f"{time.time() - start:.0f}s", flush=True)
    (OUT / "fix_ablation.md").write_text(report() + "\n")
    print(report())


if __name__ == "__main__":
    main()
