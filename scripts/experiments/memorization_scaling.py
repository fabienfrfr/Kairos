"""Figure 4 bis: the one-example memorization protocol with 1, 2, 4, 8 examples per modality.

Every row is cropped to about the same number of modality tokens, batch 1, rate 8e-3, and the number of steps grows with the
number of windows so that every window is seen about PASSES times. Usage: python scripts/experiments/memorization_scaling.py run|plot
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import check_pretraining_readiness as rd
import learning_curves as lc
import modality_scale_grid as grid
from exploration.measures import crop_row
from exploration.style import COLORS, RC

RESULTS = ROOT / "docs" / "experiments" / "results" / "memorization_scaling"
SIZES, TARGET, PASSES, SEED = (1, 2, 4, 8), 128, 300, 0


def steps_for(windows: int, passes: int = PASSES) -> int:
    return passes * windows


def cropped(rows: list, modality: str, factor: int | None, tokenizer) -> list:
    if modality == "video_caption":
        return grid.crop_all(rows, modality, factor, TARGET, tokenizer)
    return [crop_row(r, modality, factor, TARGET, tokenizer)[0] for r in rows]


def prepare(spec_path: str, work: Path) -> None:
    """Load the rows once and write, per size, the cropped training and unseen rows."""
    if all((work / f"n{n}" / "rows.pkl").exists() for n in SIZES):
        return
    import yaml

    from kairos.hf_data import load_hf_examples
    from kairos.tokenizer import KairosTokenizer

    groups = rd.group_by_modality(load_hf_examples(yaml.safe_load(Path(spec_path).read_text())["hf_data"])[0])
    tok, top = KairosTokenizer(), max(SIZES)
    cut = {
        m: [cropped(part, m, rd.REAL_SCALE_FACTORS.get(m), tok) for part in (rows[:top], rows[top : 2 * top])]
        for m, rows in groups.items()
    }
    for n in SIZES:
        (work / f"n{n}").mkdir(parents=True, exist_ok=True)
        rows = tuple([r for m in cut for r in cut[m][part][:n]] for part in (0, 1))
        (work / f"n{n}" / "rows.pkl").write_bytes(pickle.dumps(rows))


def count_windows(folder: Path, config: str) -> int:
    train, held = pickle.loads((folder / "rows.pkl").read_bytes())
    pipe = rd.build_pipeline_from_config(
        train, held, 1, rd.REAL_SCALE_FACTORS, str(folder / "count"), 0.008, False, config
    )
    pipe.build()
    return len(pipe.dataset)


def done(path: Path) -> bool:
    return path.exists() and json.loads(path.read_text())["complete"]


def run(opts) -> None:
    start, work = time.time(), Path(opts.work)
    prepare(opts.spec, work)
    RESULTS.mkdir(parents=True, exist_ok=True)
    for n in SIZES:
        out, folder = RESULTS / f"n{n}.json", work / f"n{n}"
        if done(out):
            continue
        meta = folder / "windows.txt"
        if not meta.exists():
            meta.write_text(str(count_windows(folder, opts.config)))
        steps = steps_for(int(meta.read_text()))
        left = opts.budget_s - (time.time() - start)
        if left < 40:
            break
        result = lc.run(
            argparse.Namespace(
                command="run",
                source="hf",
                spec=opts.spec,
                config=opts.config,
                rows=n,
                steps=steps,
                batch_size=1,
                lr=0.008,
                seed=SEED,
                eval_every=steps // 10,
                eval_batches=64,
                ckpt_every=50,
                budget_s=left,
                stop_after=None,
                work=str(folder),
                out=str(out),
                data=None,
                modality=None,
                scale_factors=None,
            )
        )
        print(f"n={n} step {result['step']}/{steps} CE {result['log'][-1]['ce']['train']['all']:.3f}", flush=True)
        if not result["complete"]:
            break
    print(f"{sum(not done(RESULTS / f'n{n}.json') for n in SIZES)} sizes left")


def plot(out_path: str) -> None:
    """One panel per modality and size: training CE against passes over the data."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(RC)

    runs = {n: json.loads((RESULTS / f"n{n}.json").read_text()) for n in SIZES if done(RESULTS / f"n{n}.json")}
    fig, axes = plt.subplots(2, 4, figsize=(6.7, 3.6), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, ["all", *lc.COLORS], strict=False):
        for color, (n, result) in zip(COLORS, runs.items(), strict=False):
            x = [r["step"] / result["windows"]["train"] for r in result["log"]]
            ce = [r["ce"]["train"] for r in result["log"]]
            y = [c["all"] if name == "all" else c["by_modality"][name] for c in ce]
            ax.plot(x, y, color=color, label=f"{n} row{'s' * (n > 1)} per modality")
        ax.axhline(math.log(290), color="grey", linewidth=0.8, linestyle=":", label="uniform guess")
        ax.axhline(0.5, color="grey", linewidth=0.8, linestyle="--", label="0.5 nat threshold")
        ax.set_yscale("log")
        ax.set_title(name.lower(), loc="left")
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center")
    fig.supxlabel("passes over the training windows", fontsize=8)
    fig.supylabel("training CE (nats, log)", fontsize=8)
    fig.tight_layout(pad=0.4)
    fig.savefig(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "plot"])
    parser.add_argument("--spec", default=str(ROOT / "configs" / "pretrain_real.yaml"))
    parser.add_argument("--config", default=str(ROOT / "configs" / "pretrain_real.yaml"))
    parser.add_argument("--budget-s", type=float, default=230)
    parser.add_argument("--work", default="/tmp/memscale")
    parser.add_argument("--out", default=str(ROOT / "docs" / "paper" / "fig_memorization_scaling.pdf"))
    opts = parser.parse_args()
    run(opts) if opts.command == "run" else plot(opts.out)


if __name__ == "__main__":
    main()
