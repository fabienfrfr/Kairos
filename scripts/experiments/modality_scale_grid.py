"""Equal-length grid over the per-modality scale factors, scored by the gain over a unigram floor.

Every (modality, factor) of the `scale` stage of configs/explore.yaml is trained alone for a few steps on rows cropped to the
same number of modality tokens at every factor (training and unseen rows). Gain = unigram floor at that factor minus the
plain cross-entropy on unseen rows. `floor` is fitted on the training tokens; `floor_large` on many other cropped rows.
Crops change the content and the token statistics with the factor, so compare gains within a modality first.

Usage: python scripts/experiments/modality_scale_grid.py run|table|plot [--budget-s N]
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
import yaml
from exploration.measures import crop_row, modality_tokens, unigram_floor
from exploration.modalities import KEY, LABEL, ORDER

RESULTS = ROOT / "docs" / "experiments" / "results" / "scale_grid"
SUMMARY = RESULTS.parent / "scale_grid_summary.json"
ROWS, LARGE_ROWS = 8, 200


def plan_grid(plan_path: Path = ROOT / "configs" / "explore.yaml") -> dict[str, list[int]]:
    stage = next(s for s in yaml.safe_load(plan_path.read_text())["stages"] if s["name"] == "scale")
    return {m: list(stage["space"]["scale"][m]) for m in ORDER}


def jobs() -> list[tuple[str, int]]:
    return [(m, f) for m, factors in plan_grid().items() for f in factors]


def target_tokens(rows: list, modality: str, factors: list[int], tokenizer) -> int:
    """Length reachable at every factor: the coarsest full length, lowered to what the finest crop reaches."""
    mean = lambda values: int(sum(values) / len(values))
    coarse = mean([modality_tokens(r, modality, max(factors), tokenizer) for r in rows])
    finest = mean([crop_row(r, modality, min(factors), coarse, tokenizer)[1] for r in rows])
    if modality == "video_caption":
        return video_target(rows[0], factors, min(coarse, finest), tokenizer)
    return min(coarse, finest)


def video_crops(row: dict, factor: int, tokenizer) -> dict[int, dict]:
    """Token count -> row cropped to (frames, side); the most frames win among equal counts."""
    from kairos.dataset import pack_multimodal_data, unpack_multimodal_data

    video = unpack_multimodal_data(row["data"])["video"]
    out: dict[int, dict] = {}
    for frames in range(1, video.shape[0] + 1):
        for side in range(1, video.shape[1] + 1):
            cut = {**row, "data": pack_multimodal_data({"video": video[:frames, :side, :side]})}
            out[modality_tokens(cut, "video_caption", factor, tokenizer)] = cut
    return out


def video_target(row: dict, factors: list[int], wanted: int, tokenizer) -> int:
    """Count closest to `wanted` in the worst case over factors, among counts near the finest factor's choices."""
    per_factor = [video_crops(row, f, tokenizer) for f in factors]

    def error(n: int) -> tuple[int, int]:
        return max(min(abs(c - n) for c in crops) for crops in per_factor), abs(n - wanted)

    return min((n for n in per_factor[0] if 0.4 * wanted <= n <= 1.2 * wanted), key=error)


def crop_all(rows: list, modality: str, factor: int, target: int, tokenizer) -> list:
    if modality == "video_caption":
        crops = [video_crops(r, factor, tokenizer) for r in rows]
        return [c[min(c, key=lambda n: abs(n - target))] for c in crops]
    return [crop_row(r, modality, factor, target, tokenizer)[0] for r in rows]


def modality_ids(rows: list, modality: str, factor: int, tokenizer) -> list[int]:
    from kairos.dataset import _segments_for
    from kairos.tokenizer import Modality

    out: list[int] = []
    for row in rows:
        enc = tokenizer.encode_multimodal(_segments_for(row, {modality: factor}))
        out += enc["input_ids"][enc["modality_ids"] == int(Modality[KEY[modality]])].tolist()
    return out


def prepare(opts) -> dict:
    """Load the rows once; write per job the cropped rows and the floors, and the plan next to the results."""
    from kairos.hf_data import load_hf_examples
    from kairos.tokenizer import KairosTokenizer

    meta_path = Path(opts.work) / "meta.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    spec = yaml.safe_load(Path(opts.spec).read_text())["hf_data"]
    groups = rd.group_by_modality(load_hf_examples({**spec, "text_pct": 0})[0])
    tok, meta = KairosTokenizer(), {}
    for modality, factors in plan_grid().items():
        rows = groups[modality]
        train, held, other = rows[:ROWS], rows[ROWS : 2 * ROWS], rows[2 * ROWS : 2 * ROWS + LARGE_ROWS]
        target = target_tokens(train, modality, factors, tok)
        for factor in factors:
            cut = [crop_all(x, modality, factor, target, tok) for x in (train, held, other)]
            ids = [modality_ids(x, modality, factor, tok) for x in cut]
            folder = Path(opts.work) / f"{modality}_{factor}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "rows.pkl").write_bytes(pickle.dumps((cut[0], cut[1])))
            meta[f"{modality}_{factor}"] = {
                "target": target,
                "train_tokens_per_row": len(ids[0]) / len(train),
                "heldout_tokens_per_row": len(ids[1]) / len(held),
                "floor": unigram_floor(ids[0], ids[1], len(tok)),
                "floor_large": unigram_floor(ids[2], ids[1], len(tok)),
                "large_rows": len(other),
            }
    meta_path.write_text(json.dumps(meta))
    plan = {"factors": plan_grid(), "rows": ROWS, "steps": opts.steps, "batch_size": opts.batch_size, "lr": opts.lr,
            "seed": 0, "eval_every": opts.eval_every, "crop": "equal modality tokens, training and unseen rows",
            "targets": {m: meta[f"{m}_{f[0]}"]["target"] for m, f in plan_grid().items()}}  # fmt: skip
    (RESULTS / "plans").mkdir(parents=True, exist_ok=True)
    (RESULTS / "plans" / "equal_length.json").write_text(json.dumps(plan, indent=1))
    return meta


def job_args(modality: str, factor: int, opts) -> argparse.Namespace:
    return argparse.Namespace(
        command="run", source="hf", spec=opts.spec, config=opts.config, rows=ROWS, steps=opts.steps, batch_size=opts.batch_size,
        lr=opts.lr, seed=0, eval_every=opts.eval_every, eval_batches=16, ckpt_every=10, budget_s=opts.budget_s, stop_after=None,
        work=str(Path(opts.work) / f"{modality}_{factor}"), out=str(RESULTS / f"{modality}_{factor}.json"), data=None,
        modality=modality, scale_factors=json.dumps({modality: factor}),
    )  # fmt: skip


def done(path: Path) -> bool:
    """A finished run of this grid (runs of the older full-length grid carry no floor)."""
    if not path.exists():
        return False
    result = json.loads(path.read_text())
    return result["complete"] and "grid" in result


def run_grid(opts) -> None:
    start = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    meta = prepare(opts)
    for modality, factor in jobs():
        path = RESULTS / f"{modality}_{factor}.json"
        if done(path):
            continue
        args = job_args(modality, factor, opts)
        args.budget_s = opts.budget_s - (time.time() - start)
        if args.budget_s < 40:
            break
        result = lc.run(args)
        if not result["complete"]:
            break
        result["grid"] = meta[f"{modality}_{factor}"]
        path.write_text(json.dumps(result, indent=1))
        print(f"{modality} {factor} done", flush=True)
    left = sum(not done(RESULTS / f"{m}_{f}.json") for m, f in jobs())
    print(f"{left} runs left")


def summarize(result: dict, modality: str, factor: int) -> dict:
    log, grid = result["log"], result["grid"]
    series = {s: [r["ce"][s]["by_modality"][KEY[modality]] for r in log] for s in ("train", "heldout")}
    return {
        "modality": modality, "factor": factor, **grid, "windows": result["windows"]["train"],
        "steps": [r["step"] for r in log], "train": series["train"], "heldout": series["heldout"],
        "gain": [grid["floor"] - v for v in series["heldout"]],
        "gain_large": [grid["floor_large"] - v for v in series["heldout"]],
    }  # fmt: skip


def load_summaries() -> list[dict]:
    return [
        summarize(json.loads((RESULTS / f"{m}_{f}.json").read_text()), m, f)
        for m, f in jobs()
        if done(RESULTS / f"{m}_{f}.json")
    ]


def table_latex(summaries: list[dict]) -> str:
    return "\n".join(
        f"{LABEL[s['modality']]} & {s['factor']} & {s['train_tokens_per_row']:.0f} & {s['train'][-1]:.2f} & "
        f"{s['heldout'][-1]:.2f} & {s['floor']:.2f} & {s['floor_large']:.2f} & "
        f"${s['gain'][-1]:+.2f}$ & ${s['gain_large'][-1]:+.2f}$ \\\\"
        for s in summaries
    )


def plot(summaries: list[dict], out_path: str) -> None:
    """Heatmaps of the gain (rows: modality and factor, columns: step) for the two floors."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})
    import numpy as np
    from heatmap_style import GAIN_CMAP, gain_norm

    labels = [f"{LABEL[s['modality']]} {s['factor']}" for s in summaries]
    mats = [np.array([s[k] for s in summaries]) for k in ("gain", "gain_large")]
    low = min(min(m.min() for m in mats), -0.01)
    norm = gain_norm(low, max(max(m.max() for m in mats), 0.01))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 5.6), sharey=True)
    titles = ("floor fitted on the training tokens", "floor fitted on more rows")
    for ax, mat, title in zip(axes, mats, titles, strict=True):
        image = ax.imshow(mat, aspect="auto", cmap=GAIN_CMAP, norm=norm)
        steps = summaries[0]["steps"]
        ax.set_xticks(range(len(steps)), steps)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("optimizer step")
        for i, value in enumerate(mat[:, -1]):
            ink = "white" if value < 0.6 * low or value > 0.14 else "black"
            ax.text(len(steps) - 1, i, f"{value:+.2f}", ha="center", va="center", fontsize=5.5, color=ink)
        for k in range(1, len(labels)):
            if labels[k].split()[0] != labels[k - 1].split()[0]:
                ax.axhline(k - 0.5, color="black", linewidth=1)
    axes[0].set_yticks(range(len(labels)), labels, fontsize=6.5)
    fig.colorbar(image, ax=axes, label="gain on unseen rows (nats; above 0 beats the unigram)", shrink=0.8)
    fig.savefig(out_path, bbox_inches="tight")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "table", "plot"])
    parser.add_argument("--spec", default=str(ROOT / "configs" / "pretrain_real.yaml"))
    parser.add_argument("--config", default=str(ROOT / "configs" / "pretrain_real.yaml"))
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.008)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--budget-s", type=float, default=230)
    parser.add_argument("--work", default="/tmp/scale_grid")
    parser.add_argument("--out", default=str(ROOT / "docs" / "paper" / "fig_scale_grid.pdf"))
    opts = parser.parse_args()
    if opts.command == "run":
        run_grid(opts)
        return
    summaries = load_summaries()
    if opts.command == "plot":
        plot(summaries, opts.out)
        return
    SUMMARY.write_text(json.dumps(summaries, indent=1))
    print(table_latex(summaries))


if __name__ == "__main__":
    main()
