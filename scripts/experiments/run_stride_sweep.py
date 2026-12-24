"""Single-scale direct stride sweep (planned_experiments.md item 1): patch size P via model.stride with num_scales: 1.

One real memorization example per modality, repeated like the §12 setup (16 copies), then the next unseen row for a
reference CE. Protocol of `ablations_codec_attention.md` §12: 600 steps, mask p_max 0.3, no mask reweight, lr 1e-3, seeds 0-4.
Outputs per-run JSON with the full step-wise logs to docs/experiments/results/stride_sweep/.

Usage (one process per modality is fine, they are independent):
  python scripts/experiments/run_stride_sweep.py --modality image_caption [--strides 3 5 9 16 25] [--seeds 0 1 2]
Finished runs are skipped; a run interrupted by a time budget resumes from its work-folder checkpoint.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import learning_curves as lc

RESULTS = ROOT / "docs" / "experiments" / "results" / "stride_sweep"
BASE = ROOT / "configs" / "pretrain_real.yaml"  # real-data base config; only num_scales/stride are overridden
STRIDES = (3, 5, 9, 16, 25)
COPIES = 16  # like the §12 memorization set: one example repeated 16 times, batch 4 -> 4 optimizer steps/epoch


def load_rows(modality: str) -> tuple[list, list]:
    """`COPIES` copies of the first row of `modality` (train, memorization) and the next unseen row (held-out reference)."""
    from kairos.hf_data import fetch_github

    dirs = fetch_github("fabienfrfr/Kairos@datasets") if not (ROOT / "data" / "keep-it-simple-multimodal").exists() else {
        "text_repo": ROOT / "data" / "keep-it-simple",
        "multimodal_repo": ROOT / "data" / "keep-it-simple-multimodal",
    }
    from datasets import load_dataset

    rows = [dict(r) for r in load_dataset(str(dirs["multimodal_repo"]), split="train")]
    group = [r for r in rows if r["modality"] == modality]
    if not group:
        raise SystemExit(f"no {modality} rows in the multimodal dataset")
    return [dict(group[0]) for _ in range(COPIES)], [dict(group[1])]


def out_path(modality: str, stride: int, seed: int) -> Path:
    return RESULTS / f"{modality}_p{stride}_seed{seed}.json"


def run_one(modality: str, stride: int, seed: int, steps: int, budget_s: float | None) -> dict | None:
    import yaml
    from exploration.plan import apply_overrides

    out = out_path(modality, stride, seed)
    if out.exists() and (done := json.loads(out.read_text()))["complete"]:
        print(f"skip {modality} p{stride} seed {seed}", flush=True)
        return done
    overrides = {"model.num_scales": 1, "model.stride": stride}
    base = apply_overrides(yaml.safe_load(BASE.read_text()), overrides)
    work = Path("/tmp/opencode/stride_sweep") / f"{modality}_p{stride}_seed{seed}"
    args = argparse.Namespace(
        command="run", source=None, spec=None, config=str(work / "config.yaml"), rows=COPIES, steps=steps,
        batch_size=4, lr=0.001, seed=seed, eval_every=20, eval_batches=8, ckpt_every=50, progress=False,
        budget_s=budget_s if budget_s else 1e9, stop_after=None, work=str(work), out=str(out), data=None,
        modality=None, scale_factors=None,
        # §12 protocol: fixed p_max 0.3, no mask reweight (the learning_curves REGIME keys)
        mask_p_max=0.3, mask_reweight=False, mask_path=None, mask_sampling=None,
    )  # fmt: skip
    work.mkdir(parents=True, exist_ok=True)
    (work / "config.yaml").write_text(yaml.safe_dump(base))
    rows = load_rows(modality)
    cache = work / "rows.pkl"
    if not cache.exists():
        cache.write_bytes(pickle.dumps(rows))  # select_rows loads it instead of the datasets
    t0 = time.time()
    result = lc.run(args)
    result["stride_overrides"] = overrides
    result["seconds"] = round(time.time() - t0, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"done {modality} p{stride} seed {seed}: {result['seconds']:.0f}s", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modality", required=True, help="one of image_caption/video_caption/lidar/audio_caption/control")
    parser.add_argument("--strides", type=int, nargs="+", default=list(STRIDES), help="patch sizes P to sweep")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--budget-s", type=float, default=None, help="stop this process after this many seconds")
    args = parser.parse_args()
    start = time.time()
    for stride in args.strides:
        for seed in args.seeds:
            run_one(args.modality, stride, seed, args.steps, args.budget_s)
            if args.budget_s and time.time() - start > args.budget_s:
                print("budget reached", flush=True)
                return


if __name__ == "__main__":
    main()
