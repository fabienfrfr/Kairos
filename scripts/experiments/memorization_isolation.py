"""Does one row still memorize alone? The n=1 case of memorization_scaling, one modality per run.

Each arm trains one row of one modality (cropped to TARGET tokens), batch 1, rate 8e-3, PASSES passes over its windows.
Usage: python scripts/experiments/memorization_isolation.py run|table [--budget-s N]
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
import check_pretraining_readiness as rd
import learning_curves as lc
import memorization_scaling as mem
import yaml
from exploration.modalities import KEY

RESULTS = ROOT / "docs" / "experiments" / "results" / "memorization_isolation"
ARMS: dict[str, list[tuple[str, int | None]]] = {
    "text_alone": [("text", None)],
    "image_alone": [("image_caption", 2)],
    "audio16_alone": [("audio_caption", 16)],
    "audio32_alone": [("audio_caption", 32)],
    "text_two_rows": [("text", None), ("text", None)],
    "text_and_image": [("text", None), ("image_caption", 2)],
    "text_and_image_x4": [("text", None), ("image_caption", 2)],
}
LONG = {"text_and_image_x4": 4}  # passes multiplier
SEEDS = (0, 1, 2)


def arm_factors(members: list[tuple[str, int | None]]) -> dict:
    return {**rd.REAL_SCALE_FACTORS, **{m: f for m, f in members if f}}


def prepare(arm: str, opts, work: Path) -> None:
    if (work / "rows.pkl").exists():
        return
    from kairos.hf_data import load_hf_examples
    from kairos.tokenizer import KairosTokenizer

    groups = rd.group_by_modality(load_hf_examples(yaml.safe_load(Path(opts.spec).read_text())["hf_data"])[0])
    tok, seen = KairosTokenizer(), {}
    train, held = [], []
    for modality, factor in ARMS[arm]:
        i = seen[modality] = seen.get(modality, -1) + 1
        train += mem.cropped(groups[modality][i : i + 1], modality, factor, tok)
        held += mem.cropped(groups[modality][8 + i : 9 + i], modality, factor, tok)
    work.mkdir(parents=True, exist_ok=True)
    (work / "rows.pkl").write_bytes(pickle.dumps((train, held)))


def seeds_of(arm: str) -> tuple[int, ...]:
    return SEEDS


def result_path(arm: str, seed: int) -> Path:
    return RESULTS / (f"{arm}.json" if seed == 0 else f"{arm}_seed{seed}.json")


def run(opts) -> None:
    start = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    for arm, members in ARMS.items():
        for seed in seeds_of(arm):
            out = result_path(arm, seed)
            work = Path(opts.work) / (arm if seed == 0 else f"{arm}_seed{seed}")
            if mem.done(out):
                continue
            base = Path(opts.work) / arm / "rows.pkl"
            if seed and base.exists() and not (work / "rows.pkl").exists():
                work.mkdir(parents=True, exist_ok=True)
                (work / "rows.pkl").write_bytes(base.read_bytes())
            prepare(arm, opts, work)
            if not (work / "windows.txt").exists():
                (work / "windows.txt").write_text(str(mem.count_windows(work, opts.config)))
            steps = mem.steps_for(int((work / "windows.txt").read_text()), mem.PASSES * LONG.get(arm, 1))
            left = opts.budget_s - (time.time() - start)
            if left < 40:
                print(f"{pending()} runs left")
                return
            result = lc.run(
                argparse.Namespace(
                    command="run",
                    source="hf",
                    spec=opts.spec,
                    config=opts.config,
                    rows=len(members),
                    steps=steps,
                    batch_size=1,
                    lr=0.008,
                    seed=seed,
                    eval_every=steps // 10,
                    eval_batches=16,
                    ckpt_every=50,
                    budget_s=left,
                    stop_after=None,
                    work=str(work),
                    out=str(out),
                    data=None,
                    modality=None,
                    scale_factors=json.dumps(arm_factors(members)),
                )
            )
            print(
                f"{arm} seed {seed} step {result['step']}/{steps} CE {result['log'][-1]['ce']['train']['all']:.3f}",
                flush=True,
            )
            if not result["complete"]:
                print(f"{pending()} runs left")
                return
    print(f"{pending()} runs left")


def pending() -> int:
    return sum(not mem.done(result_path(a, s)) for a in ARMS for s in seeds_of(a))


def summarize() -> dict[str, dict]:
    """Per arm: the steps and, per modality of the arm, the training CE of every seed (seed order)."""
    out = {}
    for arm, members in ARMS.items():
        names = list(dict.fromkeys(KEY[m] for m, _ in members))
        runs = [json.loads(result_path(arm, s).read_text()) for s in seeds_of(arm) if mem.done(result_path(arm, s))]
        if runs:
            by = [r["log"][-1]["ce"]["train"]["by_modality"] for r in runs]
            out[arm] = {
                "steps": runs[0]["log"][-1]["step"],
                "seeds": len(runs),
                "by_modality": {n: [b[n] for b in by] for n in names},
            }
    return out


LABELS = {
    "text_alone": "Text alone", "image_alone": "Image alone (factor 2)", "audio16_alone": "Audio alone (factor 16)",
    "audio32_alone": "Audio alone (factor 32)", "text_two_rows": "Two text rows",
    "text_and_image": "Text + image", "text_and_image_x4": "Text + image, 4x the passes",
}  # fmt: skip


def table_latex(summary: dict[str, dict]) -> str:
    """One row per arm and modality: mean (min--max) of the training CE over the seeds."""
    rows = []
    for arm, value in summary.items():
        for name, ce in value["by_modality"].items():
            label = LABELS[arm] + (
                f" ({name.lower()})" if len(value["by_modality"]) > 1 or arm == "text_two_rows" else ""
            )
            span = f"{sum(ce) / len(ce):.3f} ({min(ce):.3f}--{max(ce):.3f})" if len(ce) > 1 else f"{ce[0]:.3f}"
            rows.append(f"{label} & {value['steps']} & {value['seeds']} & {span} \\\\")
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "table"])
    parser.add_argument("--spec", default=str(ROOT / "configs" / "pretrain_real.yaml"))
    parser.add_argument("--config", default=str(ROOT / "configs" / "pretrain_real.yaml"))
    parser.add_argument("--budget-s", type=float, default=230)
    parser.add_argument("--work", default="/tmp/memiso")
    opts = parser.parse_args()
    run(opts) if opts.command == "run" else print(table_latex(summarize()))


if __name__ == "__main__":
    main()
