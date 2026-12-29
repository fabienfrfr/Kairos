"""Variants of tab:sweeps (the original runs were manual): each one is a `kairos overfit` of an ablation config.

Usage: python scripts/experiments/run_tab_sweeps.py [--budget-s 280]
Finished runs are skipped; results go to docs/experiments/results/tab_sweeps.json (per-step losses in curves/).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml
from run_convergence_experiments import OUT, ROOT, derive_curve_stats, load, parse_output

# name: (base arm, {section: {key: value}}, steps)
VARIANTS = {
    **{f"layers{n}": ("baseline", {"model": {"n_layers": n}}, 600) for n in (1, 2, 4)},
    "layers8": ("baseline", {"model": {"n_layers": 8}}, 300),
    "moe_top1": ("moe_top1", {}, 600),
    "moe_top2": ("moe_top2", {}, 600),
    **{f"clip{int(c)}": ("codec_conv_cpg8", {"train": {"mask_reweight_clip": c}}, 600) for c in (3.0, 30.0)},
    **{f"attnres{b}": ("baseline", {"model": {"attnres_block_size": b, "n_layers": 4}}, 600) for b in (4, 8, 16)},
    **{f"scales{s}": ("baseline", {"model": {"num_scales": s}}, 600) for s in (2, 3, 4)},
    **{f"len{n}": ("baseline", {"data": {"max_len": n}}, 600) for n in (64, 128, 256)},
    **{f"batch{b}": ("baseline", {"data": {"batch_size": b}}, 600) for b in (1, 4, 16)},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-s", type=float, default=None)
    args = parser.parse_args()
    start = time.time()
    results = load("tab_sweeps")
    done = {r["arm"] for r in results}
    out_dir = Path("/tmp/tab_sweeps")
    out_dir.mkdir(exist_ok=True)
    for name, (base, changes, steps) in VARIANTS.items():
        arm = f"sweep_{name}"
        if arm in done:
            continue
        if args.budget_s is not None and time.time() - start > args.budget_s:
            print("budget reached; rerun the same command to continue", flush=True)
            return
        config = yaml.safe_load((ROOT / "configs" / "ablations" / f"{base}.yaml").read_text())
        for section, values in changes.items():
            config[section].update(values)
        path = out_dir / f"{arm}.yaml"
        path.write_text(yaml.safe_dump(config))
        curve = OUT / "curves" / f"{arm}_0.json"
        curve.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "kairos.cli", "overfit", str(path), "--steps", str(steps), "--seed", "0"]
        cmd += ["--log-every", "0", "--save-curve", str(curve)]
        cmd += ["--checkpoint", str(ROOT / ".work" / "ckpt" / f"{arm}.pt")]
        run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
        record = {"experiment": "tab_sweeps", "arm": arm, "seed": 0, "steps": steps}
        record.update(parse_output(run.stdout + run.stderr))
        record.update(derive_curve_stats(json.loads(curve.read_text())))
        results.append(record)
        (OUT / "tab_sweeps.json").write_text(json.dumps(results, indent=1) + "\n")
        print(arm, f"{time.time() - start:.0f}s", flush=True)
    print(f"tab_sweeps complete ({OUT / 'tab_sweeps.json'})", flush=True)


if __name__ == "__main__":
    main()
