"""Learning curves of the multimodal model on real rows: memorization set versus unseen rows, per modality.

A small set of real rows per modality is the training set (memorization) and the next rows of the same modality are never
trained on (held-out); every --eval-every steps the plain cross-entropy (linear path, p ~ U(0, 1), no 1/p weight, seeded masks)
is measured per modality on both. The loop is deterministic step by step (batch order and masks depend on seed and step) and
resumable: rerun the same command after a time limit and it continues from the last checkpoint.

Usage:
  python scripts/experiments/learning_curves.py run --steps 400 --out docs/experiments/results/learning_curves/learning_curves_real.json
  python scripts/experiments/learning_curves.py plot --data docs/experiments/results/learning_curves/learning_curves_real.json --out docs/paper/fig_learning_curves.pdf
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

REGIME = {"mask_p_max": 1.0, "mask_reweight": True, "mask_path": "linear", "mask_sampling": "uniform"}


def regime_from_args(args) -> dict:
    """The mask/marking regime for a run: REGIME by default, overridden by any of its keys set on the args
    (not None), e.g. the convergence protocol's --mask-p-max 0.3 / no-reweight flags."""
    return {**REGIME, **{k: v for k, v in vars(args).items() if k in REGIME and v is not None}}


def split_rows(examples: list, rows: int) -> tuple[list, list]:
    """First `rows` examples of every modality as the training set and the next `rows` as held-out rows."""
    train, held = [], []
    for group in rd.group_by_modality(examples).values():
        train += group[:rows]
        held += group[rows : 2 * rows]
    return train, held


def scale_factors_of(args) -> dict:
    """--scale-factors JSON if given, else the real-data factors (hf) or the synthetic-study ones."""
    given = getattr(args, "scale_factors", None)
    if given:
        return json.loads(given)
    return rd.REAL_SCALE_FACTORS if args.source == "hf" else rd.DEFAULT_SCALE_FACTORS


def select_rows(args) -> tuple[list, list]:
    """Training and held-out rows; cached in the work folder so that a resumed call does not reload the datasets."""
    cache = Path(args.work) / "rows.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    if args.source == "hf":
        import yaml

        from kairos.hf_data import load_hf_examples

        spec = yaml.safe_load(Path(args.spec).read_text())["hf_data"]
        if getattr(args, "modality", None) not in (None, "text"):
            spec = {**spec, "text_pct": 0}  # a single multimodal modality needs none of the text
        examples = load_hf_examples(spec)[0]
    else:
        rows = rd.synthetic_rows(args.rows * 2, 0)
        examples = [r for name in rd.MODALITIES for r in rows[name]]
    if getattr(args, "modality", None):
        examples = [e for e in examples if e["modality"] == args.modality]
    pair = split_rows(examples, args.rows)
    Path(args.work).mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(pair))
    return pair


def batch_indices(n: int, batch_size: int, step: int, seed: int) -> list[int]:
    """Indices of the windows of one step: a seeded permutation per epoch, so any step can be recomputed."""
    import torch

    per_epoch = max(1, n // batch_size)
    generator = torch.Generator().manual_seed(seed * 7919 + step // per_epoch)
    order = torch.randperm(n, generator=generator).tolist()
    start = (step % per_epoch) * batch_size
    return order[start : start + batch_size]


def missing_modalities(ce: dict) -> list[str]:
    """Modalities measured on the training windows but absent from the held-out windows (a truncated evaluation)."""
    return sorted(set(ce["train"]["by_modality"]) - set(ce["heldout"]["by_modality"]))


def evaluate(pipe, eval_batches: int) -> dict:
    ce = {
        "train": rd.plain_ce_by_modality(pipe, pipe.loader, eval_batches),
        "heldout": rd.plain_ce_by_modality(pipe, pipe.eval_loader, eval_batches),
    }
    if missing := missing_modalities(ce):
        raise SystemExit(
            f"held-out windows miss {missing}: raise --eval-batches so that the evaluation covers every window"
        )
    return ce


def unigram_floors(pipe) -> dict:
    """Per modality: unseen-token CE of a Laplace unigram fitted on the training tokens."""
    from exploration.measures import unigram_floor

    from kairos.tokenizer import Modality

    def tokens(loader):
        out: dict[int, list[int]] = {}
        for batch in loader:
            keep = batch["mask"].bool()
            for m, t in zip(batch["modality_ids"][keep].tolist(), batch["input_ids"][keep].tolist(), strict=True):
                out.setdefault(m, []).append(t)
        return out

    train, held = tokens(pipe.loader), tokens(pipe.eval_loader)
    return {Modality(m).name: unigram_floor(train[m], held[m], len(pipe.tokenizer)) for m in held if m in train}


def _step_bar(args, step: int):
    if not getattr(args, "progress", False):
        return None
    from tqdm import tqdm

    return tqdm(total=args.steps, initial=step, desc="  steps", unit="step", leave=False, dynamic_ncols=True)


def run(args) -> dict:
    import torch
    from torch.utils.data import default_collate

    from kairos.trainer import make_optimizer, make_scheduler

    started = time.time()
    train_rows, held_rows = select_rows(args)
    pipe = rd.build_pipeline_from_config(
        train_rows, held_rows, args.batch_size, scale_factors_of(args),
        str(Path(args.work) / "pipe"), args.lr, False, args.config,
    )  # fmt: skip
    torch.manual_seed(args.seed)
    pipe.train_config.seed = args.seed  # build() seeds python, numpy and torch with this
    pipe.build()
    tc, trainer = pipe.train_config, pipe.hf_trainer
    # REGIME by default; any of its keys set on the args (not None) override it (e.g. the §12 flags 0.3 / no reweight)
    for key, value in regime_from_args(args).items():
        setattr(trainer, key, value)
    opt = make_optimizer(pipe.model, tc.optimizer, args.lr, tc.weight_decay, tc.adam_betas)
    sched = make_scheduler(opt, args.steps, tc.warmup_frac)
    state_path, step, log, losses, elapsed = Path(args.work) / "state.pt", 0, [], [], 0.0
    # the checkpoint is deleted once a run is complete (about 50 MB each): its result file then answers a new call
    if not state_path.exists() and Path(args.out).exists():
        done = json.loads(Path(args.out).read_text())
        same = all(done["config"].get(k) == getattr(args, k, None) for k in ("steps", "lr", "seed", "batch_size"))
        if done["complete"] and "step_loss" in done and same:
            return done
    step_loss = []  # training loss of every step (`log` only keeps a mean per evaluation)
    # a checkpoint without per-step losses predates them: start over so that the curve is complete
    if state_path.exists() and "step_loss" in torch.load(state_path, map_location="cpu", weights_only=False):
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        pipe.model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        pipe.scaler.load_state_dict(state["scaler"])
        step, log, losses, elapsed = state["step"], state["log"], state["losses"], state["elapsed"]
        step_loss = state["step_loss"]
    n = len(pipe.dataset)
    if step == 0 and not log:
        log.append(
            {"step": 0, "train_loss": None, "lr": 0.0, "ce": evaluate(pipe, args.eval_batches), "elapsed_s": 0.0}
        )
    pipe.model.train()
    stopped = False
    bar = _step_bar(args, step)
    while step < args.steps:
        if time.time() - started > args.budget_s or (args.stop_after is not None and step >= args.stop_after):
            stopped = True
            break
        idx = batch_indices(n, args.batch_size, step, args.seed)
        batch = {k: v.to(pipe.device) for k, v in default_collate([pipe.dataset[i] for i in idx]).items()}
        torch.manual_seed(args.seed * 1_000_003 + step)
        opt.zero_grad()
        with pipe._autocast():
            loss = trainer.compute_loss(pipe._forward_model, batch)
        value = loss.item()
        if not math.isfinite(value):
            raise SystemExit(f"non-finite loss at step {step}")
        pipe._optimizer_step(loss, opt, sched)
        step += 1
        losses.append(value)
        step_loss.append(value)
        if bar is not None:
            bar.update(1)
            bar.set_postfix(loss=f"{value:.3f}")
        if step % args.eval_every == 0 or step == args.steps:
            pipe.model.eval()
            row = {"step": step, "train_loss": sum(losses) / len(losses), "lr": opt.param_groups[0]["lr"]}
            row.update(ce=evaluate(pipe, args.eval_batches), elapsed_s=elapsed + time.time() - started)
            log.append(row)
            losses = []
            pipe.model.train()
        if step % args.ckpt_every == 0 or step == args.steps:
            torch.save(
                {"model": pipe.model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                 "scaler": pipe.scaler.state_dict(), "step": step, "log": log, "losses": losses, "step_loss": step_loss,
                 "elapsed": elapsed + time.time() - started},
                state_path,
            )  # fmt: skip
    if bar is not None:
        bar.close()
    if stopped:  # keep the progress of the steps since the last checkpoint
        torch.save(
            {"model": pipe.model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
             "scaler": pipe.scaler.state_dict(), "step": step, "log": log, "losses": losses, "step_loss": step_loss,
             "elapsed": elapsed + time.time() - started},
            state_path,
        )  # fmt: skip
    result = {
        "complete": step >= args.steps,
        "step": step,
        "config": {k: v for k, v in vars(args).items() if k not in ("command",)},
        "params": rd.parameter_counts(pipe.model),
        "windows": {"train": n, "heldout": len(pipe.eval_dataset) if hasattr(pipe, "eval_dataset") else None},
        "modality_token_share": rd.modality_token_share(pipe.dataset),
        "train_tokens": sum(int(pipe.dataset[i]["mask"].sum()) for i in range(n)),
        "train_rows": len(train_rows),
        "device": rd.device_info(pipe),
        "log": log,
        "step_loss": step_loss,
        "unigram_floor": unigram_floors(pipe),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    if result["complete"]:
        state_path.unlink(missing_ok=True)
    return result


COLORS = {
    "TEXT": "#1b9e77",
    "IMAGE": "#d95f02",
    "AUDIO": "#7570b3",
    "VIDEO": "#e7298a",
    "LIDAR": "#66a61e",
    "CONTROL": "#a6761d",
}


def plot(data_path: str, out_path: str, replicate_path: str | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.loads(Path(data_path).read_text())
    log = data["log"]
    steps = [r["step"] for r in log]
    chance = math.log(290)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), sharey=True)
    for split, label, ax in (
        ("train", "training windows (memorization)", axes[1]),
        ("heldout", "unseen rows", axes[2]),
    ):
        for name, color in COLORS.items():
            ys = [r["ce"][split]["by_modality"].get(name) for r in log]
            xs = [s for s, y in zip(steps, ys, strict=True) if y is not None]
            if xs:
                ax.plot(xs, [y for y in ys if y is not None], color=color, label=name.lower(), linewidth=1.4)
        ax.set_title(label, fontsize=9)
    if replicate_path:  # second run, same seed and data, other evaluation cadence: training windows only
        rep = json.loads(Path(replicate_path).read_text())["log"]
        for name, color in COLORS.items():
            pts = [(r["step"], r["ce"]["train"]["by_modality"].get(name)) for r in rep]
            axes[1].plot(
                [a for a, b in pts if b is not None],
                [b for a, b in pts if b is not None],
                color=color,
                alpha=0.35,
                linewidth=0.9,
                linestyle="--",
            )
    for split, style, label in (("train", "-", "training windows"), ("heldout", "--", "unseen rows")):
        axes[0].plot(steps, [r["ce"][split]["all"] for r in log], style, color="black", label=label, linewidth=1.6)
    axes[0].set_title("all modalities", fontsize=9)
    for ax in axes:
        ax.axhline(chance, color="grey", linewidth=0.8, linestyle=":")
        ax.set_xlabel("optimizer step")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("plain cross-entropy (nats)")
    axes[0].text(steps[-1], chance, " ln 290", va="bottom", ha="right", fontsize=7, color="grey")
    axes[0].legend(fontsize=7, frameon=False)
    handles = [plt.Line2D([], [], color=c, linewidth=1.6) for c in COLORS.values()]
    fig.legend(handles, [n.lower() for n in COLORS], loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)


def aggregate_seeds(runs: list[dict], split: str, name: str) -> tuple[list[int], list[float], list[float], list[float]]:
    """Steps, mean, min and max of the CE over runs sharing one evaluation schedule ('all' or a modality)."""
    steps = [r["step"] for r in runs[0]["log"]]
    if any([r["step"] for r in run["log"]] != steps for run in runs):
        raise ValueError("runs have different evaluation steps")

    def value(rec):
        return rec["ce"][split]["all"] if name == "all" else rec["ce"][split]["by_modality"][name]

    cols = [[value(run["log"][i]) for run in runs] for i in range(len(steps))]
    return steps, [sum(c) / len(c) for c in cols], [min(c) for c in cols], [max(c) for c in cols]


def plot_seeds(paths: list[str], out_path: str, old_path: str | None = None) -> None:
    """One panel per modality: mean and range over seeds, ln 290, unigram floor and the old run dashed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})

    runs = [json.loads(Path(p).read_text()) for p in paths]
    old = json.loads(Path(old_path).read_text())["log"] if old_path else None
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 4.4), sharex=True, sharey=True)
    names = ["all", *COLORS]
    for ax, name in zip(axes.flat, names, strict=False):
        for split, color in (("train", "#1f77b4"), ("heldout", "#d95f02")):
            steps, mean, low, high = aggregate_seeds(runs, split, name)
            ax.plot(steps, mean, color=color, linewidth=1.4)
            ax.fill_between(steps, low, high, color=color, alpha=0.25, linewidth=0)
            if old:
                values = [r["ce"][split]["all"] if name == "all" else r["ce"][split]["by_modality"][name] for r in old]
                ax.plot([r["step"] for r in old], values, "--", color=color, linewidth=0.8, alpha=0.7)
        ax.axhline(math.log(290), color="grey", linewidth=0.8, linestyle=":")
        if name != "all":
            floor = sum(r["unigram_floor"][name] for r in runs) / len(runs)
            ax.axhline(floor, color="black", linewidth=0.8, linestyle="-.")
        ax.set_title(name.lower(), fontsize=8)
        ax.grid(alpha=0.25)
    axes.flat[-1].axis("off")
    handles = [plt.Line2D([], [], color=c, linestyle=s) for c, s in
               (("#1f77b4", "-"), ("#d95f02", "-"), ("grey", "--"), ("grey", ":"), ("black", "-."))]  # fmt: skip
    labels = ["training windows", "unseen rows", "old run (audio 32)", "ln 290", "unigram floor"]
    axes.flat[-1].legend(handles, labels, loc="center", fontsize=7, frameon=False)
    fig.supxlabel("optimizer step", fontsize=8)
    fig.supylabel("plain cross-entropy (nats)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "plot"])
    parser.add_argument("--source", choices=["synthetic", "hf"], default="hf")
    parser.add_argument("--spec", default=str(ROOT / "configs" / "pretrain_real.yaml"), help="config holding `hf_data`")
    parser.add_argument("--config", default=str(ROOT / "configs" / "pretrain_real.yaml"))
    parser.add_argument(
        "--rows", type=int, default=8, help="rows per modality in the training set (and in the held-out set)"
    )
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.008)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-batches", type=int, default=20, help="batches per split; must cover every window")
    parser.add_argument("--ckpt-every", type=int, default=10)
    parser.add_argument(
        "--budget-s", type=float, default=240, help="stop cleanly after this many seconds (resume by rerunning)"
    )
    parser.add_argument("--modality", default=None, help="train and evaluate on the rows of this modality only")
    parser.add_argument(
        "--scale-factors", default=None, help='JSON, e.g. {"image_caption": 4}; default: the real-data factors'
    )
    parser.add_argument("--stop-after", type=int, default=None, help="stop cleanly after this step (used by tests)")
    parser.add_argument("--work", default="/tmp/learning_curves", help="checkpoint and row cache folder")
    parser.add_argument(
        "--out",
        default=str(ROOT / "docs" / "experiments" / "results" / "learning_curves" / "learning_curves_real.json"),
    )
    parser.add_argument("--data", default=None, help="plot: results JSON")
    parser.add_argument(
        "--replicate", default=None, help="plot: results JSON of a second run, drawn dashed on the training panel"
    )
    args = parser.parse_args()
    if args.command == "plot":
        plot(
            args.data or args.out,
            args.out if args.data else str(ROOT / "docs" / "paper" / "fig_learning_curves.pdf"),
            args.replicate,
        )
        return
    result = run(args)
    state = "complete" if result["complete"] else "budget reached, rerun the same command to continue"
    last = result["log"][-1]
    print(
        f"step {result['step']}/{args.steps} ({state}); CE train {last['ce']['train']['all']:.3f} held-out {last['ce']['heldout']['all']:.3f}"
    )


if __name__ == "__main__":
    main()
