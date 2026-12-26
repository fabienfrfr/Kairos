"""Single-scale direct stride sweep (planned_experiments.md item 1): patch size P via model.stride with num_scales: 1.

One real example per modality repeated 16 times, then the next unseen row for a reference CE. Protocol of `ablations_codec_attention.md` §12: 600 steps, mask p_max 0.3, no mask reweight, lr 1e-3, seeds 0-4.
Outputs per-run JSON with the full step-wise logs to docs/experiments/results/stride_sweep/.

Usage (runs are independent, one process per modality is fine):
  python scripts/experiments/run_stride_sweep.py [--modality lidar] [--strides 3 25] [--seeds 0] [--budget-s 270]
  python scripts/experiments/run_stride_sweep.py --report
Finished runs are skipped; a run interrupted by a time budget resumes from its work-folder checkpoint.
"""

from __future__ import annotations

import argparse
import itertools
import json
import pickle
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import learning_curves as lc

RESULTS = ROOT / "docs" / "experiments" / "results" / "stride_sweep"
BASE = ROOT / "configs" / "pretrain_real.yaml"  # real-data base config; only num_scales/stride are overridden
STRIDES = (3, 5, 9, 16, 25)
MODALITIES = ("text", "image_caption", "video_caption", "lidar", "audio_caption")
STEPS = 600
TEXT_MAX_CHARS = 1200
COPIES = 16  # like the §12 memorization set: one example repeated 16 times, batch 4 -> 4 optimizer steps/epoch


def load_rows(modality: str) -> tuple[list, list]:
    """`COPIES` copies of the first row of `modality` (memorization) and the next one (held-out)."""
    from datasets import load_dataset

    from kairos.hf_data import fetch_github, local_dirs

    dirs = local_dirs(ROOT / "data")
    if not all(path.is_dir() for path in dirs.values()):
        dirs = fetch_github("fabienfrfr/Kairos@datasets")
    if modality == "text":
        stream = load_dataset(str(dirs["text_repo"]), split="train")
        texts = (f"{r['prompt']} {r['text']}".strip() for r in stream)
        # Text rows are long documents: keep short ones so one copy fits a window like the other modalities
        short = (t for t in texts if len(t) <= TEXT_MAX_CHARS)
        group = [{"modality": "text", "text": next(short)} for _ in range(2)]
    else:
        rows = load_dataset(str(dirs["multimodal_repo"]), split="train")
        group = [dict(r) for r in rows.filter(lambda r: r["modality"] == modality).select(range(2))]
    return [dict(group[0]) for _ in range(COPIES)], [dict(group[1])]


def out_path(modality: str, stride: int, seed: int) -> Path:
    return RESULTS / f"{modality}_p{stride}_seed{seed}.json"


FIXES = {"model.codec_mixer_residual": True, "model.absolute_positions": True, "model.tie_word_embeddings": False}


def stride_overrides(stride: int) -> dict:
    """One scale of patch size `stride`, with every modality routed to it.

    The base config lists image on scales [1, 2], video [2, 3], audio [2] and lidar [1]: with `num_scales: 1` alone,
    their tokens never reach the backbone.
    """
    return {"model.num_scales": 1, "model.stride": stride, "model.modality_scales": {m: [0] for m in range(9)}}


def is_finished(out: Path, steps: int) -> bool:
    """True when `out` holds a run that reached at least `steps` steps."""
    if not out.exists():
        return False
    run = json.loads(out.read_text())
    return run["complete"] and run["step"] >= steps


def report() -> str:
    """Markdown table of the finished 600-step runs, on each run's non-text modality."""
    lines = [
        "| Modality | P | Seed | Min train CE | At step | Held-out min | Held-out final | Floor | Params |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    rows = []
    for path in RESULTS.glob("*_seed*.json"):
        if not is_finished(path, STEPS):
            continue
        run = json.loads(path.read_text())
        modality, stride, seed = re.fullmatch(r"(.+)_p(\d+)_seed(\d+)", path.stem).groups()
        key = next((k for k in run["unigram_floor"] if k != "TEXT"), "TEXT")
        train = [(r["ce"]["train"]["by_modality"][key], r["step"]) for r in run["log"]]
        held = [r["ce"]["heldout"]["by_modality"][key] for r in run["log"]]
        best, step = min(train)
        cells = (modality, stride, seed, f"{best:.2f}", step, f"{min(held):.2f}", f"{held[-1]:.2f}")
        row = (*cells, f"{run['unigram_floor'][key]:.2f}", run["params"]["total"])
        rows.append(((modality, int(stride), int(seed)), "| " + " | ".join(map(str, row)) + " |"))
    return "\n".join(lines + [line for _, line in sorted(rows)])


def run_one(modality: str, stride: int, seed: int, steps: int, budget_s: float | None) -> dict | None:
    import yaml
    from exploration.plan import apply_overrides

    out = out_path(modality, stride, seed)
    if is_finished(out, steps):
        print(f"skip {modality} p{stride} seed {seed}", flush=True)
        return json.loads(out.read_text())
    overrides = stride_overrides(stride) | (FIXES if RESULTS.name == "fixed" else {})
    base = apply_overrides(yaml.safe_load(BASE.read_text()), overrides)
    work = Path("/tmp/opencode/stride_sweep") / f"{modality}_p{stride}_seed{seed}_n{steps}_{RESULTS.name}_routed"
    args = argparse.Namespace(
        command="run", source=None, spec=None, config=str(work / "config.yaml"), rows=COPIES, steps=steps,
        batch_size=4, lr=0.001, seed=seed, eval_every=20, eval_batches=8, ckpt_every=50, progress=False,
        budget_s=1e9 if budget_s is None else budget_s, stop_after=None, work=str(work), out=str(out), data=None,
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
    result = lc.run(args)
    result["stride_overrides"] = overrides
    result["seconds"] = round(result["log"][-1]["elapsed_s"], 1)
    out.write_text(json.dumps(result, indent=1))
    state = "done" if result["complete"] else f"paused at step {result['step']}"
    print(f"{state} {modality} p{stride} seed {seed}: {result['seconds']:.0f}s", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modality", nargs="+", default=list(MODALITIES), choices=MODALITIES)
    parser.add_argument("--strides", type=int, nargs="+", default=list(STRIDES), help="patch sizes P to sweep")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--budget-s", type=float, default=None, help="stop this process after this many seconds")
    parser.add_argument("--report", action="store_true", help="print the table of finished runs and exit")
    parser.add_argument("--fixes", action="store_true", help="enable the three model fixes; results under fixed/")
    args = parser.parse_args()
    if args.fixes:
        global RESULTS
        RESULTS = RESULTS / "fixed"
    if args.report:
        print(report())
        return
    start = time.time()
    # Seeds first, so that an interrupted sweep still covers every modality and stride once
    for seed, stride, modality in itertools.product(args.seeds, args.strides, args.modality):
        left = None if args.budget_s is None else args.budget_s - (time.time() - start)
        if left is not None and left <= 0:
            print("budget reached", flush=True)
            return
        run_one(modality, stride, seed, args.steps, left)


if __name__ == "__main__":
    main()
