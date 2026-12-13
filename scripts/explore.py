"""Staged hyperparameter exploration (configs/explore.yaml): successive halving, seeds, gain over a unigram floor."""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import pickle
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_pretraining_readiness as rd
import learning_curves as lc

RESULTS = ROOT / "docs" / "experiments" / "results" / "explore"
CODECS = {"conv8": {"codec_mode": "conv", "codec_conv_channels_per_group": 8}, "patch": {"codec_mode": "patch"}}
KEY = {
    "text": "TEXT", "image_caption": "IMAGE", "video_caption": "VIDEO", "lidar": "LIDAR",
    "audio_caption": "AUDIO", "control": "CONTROL",
}  # fmt: skip


class Budget(Exception):
    pass


class Stop(Exception):
    pass


def log(msg: str) -> None:
    """Timestamped line on the console (above the bars) and in results/explore/explore.log."""
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    tqdm.write(line)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "explore.log").open("a") as fh:
        fh.write(line + "\n")


def _psnr(ref: np.ndarray, approx: np.ndarray, peak: float) -> float:
    mse = float(np.mean((ref.astype(np.float64) - approx.astype(np.float64)) ** 2))
    return math.inf if mse == 0 else 10 * math.log10(peak**2 / mse)


def _hw_roundtrip(frame: np.ndarray, f: int) -> np.ndarray:
    from kairos.tokenizer import KairosTokenizer

    small = KairosTokenizer._scale_hw(frame, f).repeat(f, 0).repeat(f, 1)
    return small[: frame.shape[0], : frame.shape[1]]


def _1d_roundtrip(x: np.ndarray, f: int) -> np.ndarray:
    from kairos.tokenizer import KairosTokenizer

    return KairosTokenizer._decimate_1d(x, f).repeat(f, axis=0)[: len(x)]


def distortion(modality: str, arrays: dict, f: int) -> float:
    """PSNR (dB, pixels) or SNR (dB, signals) after downsampling and nearest upsampling; lidar: 10*log10(1/f)."""
    if modality == "image_caption":
        return _psnr(arrays["image"], _hw_roundtrip(arrays["image"], f), 255.0)
    if modality == "video_caption":
        v = arrays["video"]
        return _psnr(v, np.stack([_hw_roundtrip(fr, f) for fr in v]), 255.0)
    if modality == "lidar":
        return -10 * math.log10(f)  # points kept: a rate, not a reconstruction error
    x = arrays["audio"] if modality == "audio_caption" else arrays["state"]
    x = x.reshape(len(x), -1).astype(np.float64)
    approx = np.stack([_1d_roundtrip(x[:, j], f) for j in range(x.shape[1])], axis=1)
    err = float(np.mean((x - approx) ** 2))
    return math.inf if err == 0 else 10 * math.log10(float(np.mean(x**2)) / err)


def _crop_arrays(arrays: dict, modality: str, frac: float) -> dict:
    """Keep a fraction of the raw example: samples, points, a square image corner or a video sub-cube."""
    if modality == "image_caption":
        side = max(1, round(arrays["image"].shape[0] * math.sqrt(frac)))
        return {"image": arrays["image"][:side, :side]}
    if modality == "video_caption":
        t, h, _, _ = arrays["video"].shape
        k = frac ** (1 / 3)
        t2, s2 = max(1, round(t * k)), max(1, round(h * k))
        return {"video": arrays["video"][:t2, :s2, :s2]}
    return {key: v[: max(1, round(len(v) * frac))] for key, v in arrays.items()}


def modality_tokens(row: dict, modality: str, factor: int | None, tokenizer) -> int:
    """Tokens of the modality itself (caption and markers excluded) at this scale factor."""
    from kairos.dataset import _segments_for
    from kairos.tokenizer import Modality

    enc = tokenizer.encode_multimodal(_segments_for(row, {modality: factor} if factor else {}))
    return int((enc["modality_ids"] == int(Modality[KEY[modality]])).sum())


def crop_row(
    row: dict, modality: str, factor: int | None, target: int, tokenizer, tol: float = 0.12
) -> tuple[dict, int]:
    """Crop a row so its modality tokens are about `target` at this factor; returns (row, tokens). Never pads."""
    from kairos.dataset import pack_multimodal_data, unpack_multimodal_data

    def encode(r):
        return modality_tokens(r, modality, factor, tokenizer)

    def cut(frac):
        if modality == "text":
            return {**row, "text": row["text"][: max(1, round(len(row["text"]) * frac))]}
        arrays = _crop_arrays(unpack_multimodal_data(row["data"]), modality, frac)
        return {**row, "data": pack_multimodal_data(arrays)}

    n = encode(row)
    if n <= target * (1 + tol):
        return row, n
    best, frac = (row, n), target / n
    for _ in range(8):
        cand = cut(min(frac, 1.0))
        c = encode(cand)
        if abs(c - target) < abs(best[1] - target):
            best = (cand, c)
        if abs(c - target) <= tol * target:
            break
        frac *= target / c
    return best


def unigram_floor(train_ids: list[int], held_ids: list[int], vocab: int) -> float:
    """Cross-entropy (nats) on held-out tokens of a Laplace-smoothed unigram fitted on the training tokens."""
    counts = np.bincount(np.asarray(train_ids, dtype=np.int64), minlength=vocab).astype(np.float64) + 1.0
    logp = np.log(counts / counts.sum())
    return float(-logp[np.asarray(held_ids, dtype=np.int64)].mean())


def keep_half(scores: dict) -> list:
    """Best half (rounded up) of candidates by mean gain, ties broken by the candidate key."""
    ranked = sorted(scores, key=lambda k: (-statistics.fmean(scores[k]), str(k)))
    return ranked[: max(1, math.ceil(len(ranked) / 2))]


def candidates(stage: dict, max_candidates: int, seed: int = 0) -> dict[str, list[dict]]:
    """Per target ("mixed" or a modality): the override dicts to try, randomly subsampled beyond max_candidates."""
    space = dict(stage["space"])
    targets = {"mixed": space} if stage["mode"] == "mixed" else {}
    if stage["mode"] == "isolated":
        scale = space.pop("scale")
        targets = {m: {"scale": fs, **space} for m, fs in scale.items()}
    out = {}
    for target, sp in targets.items():
        combos = [dict(zip(sp, vals, strict=True)) for vals in itertools.product(*sp.values())]
        if len(combos) > max_candidates:
            combos = random.Random(seed).sample(combos, max_candidates)
        out[target] = combos
    return out


def device_report() -> tuple[str, bool]:
    """One line on the torch build and the device training will use; True when a GPU is visible."""
    import torch

    build = (
        f"ROCm {torch.version.hip}"
        if torch.version.hip
        else f"CUDA {torch.version.cuda}"
        if torch.version.cuda
        else "CPU"
    )
    if torch.cuda.is_available():
        return f"torch {torch.__version__} ({build}), GPU: {torch.cuda.get_device_name(0)}", True
    return f"torch {torch.__version__} ({build}), no GPU visible: training on CPU", False


def apply_overrides(cfg: dict, overrides: dict) -> dict:
    """Dotted keys into a copy of the config; model.codec expands to the codec fields, scale and mix.* are skipped."""
    cfg = copy.deepcopy(cfg)
    for key, value in overrides.items():
        if key == "scale" or key.startswith("mix."):
            continue
        if key == "model.codec":
            cfg["model"].update(CODECS[value])
            continue
        section, name = key.split(".", 1)
        cfg.setdefault(section, {})[name] = value
    return cfg


def tag_of(overrides: dict) -> str:
    return hashlib.sha1(json.dumps(overrides, sort_keys=True).encode()).hexdigest()[:10]


class Explorer:
    def __init__(self, opts, plan: dict):
        self.opts, self.plan = opts, plan
        self.base = apply_overrides(yaml.safe_load(Path(opts.config).read_text()), plan.get("fixed", {}))
        self.deadline = time.time() + (opts.budget_s or 10**9)
        self.state_path = RESULTS / "state.json"
        fresh = {"overrides": {}, "scale": dict(rd.REAL_SCALE_FACTORS), "done": [], "stages": {}}
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else fresh
        self.rows = self.load_rows()
        self.floors: dict = {}

    def load_rows(self) -> dict:
        n, ratio = self.plan["rows"], max(self.max_text_ratio(), 1)
        cache = Path(self.opts.work) / f"rows_{self.opts.source}_{n}_{ratio}.pkl"
        if cache.exists():
            return pickle.loads(cache.read_bytes())
        if self.opts.source == "hf":
            from kairos.hf_data import load_hf_examples

            groups = rd.group_by_modality(
                load_hf_examples(yaml.safe_load(Path(self.opts.spec).read_text())["hf_data"])[0]
            )
        else:
            groups = rd.synthetic_rows(n * (ratio + 1), 0)
        out = {}
        for m, g in groups.items():
            if m in KEY:
                k = n * ratio if m == "text" else n
                out[m] = (g[:k], g[k : k + n])
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(out))
        return out

    def max_text_ratio(self) -> int:
        ratios = [r for s in self.plan["stages"] for r in s["space"].get("mix.text_ratio", [])]
        return int(max(ratios, default=1))

    def floor(self, m: str, f: int | None) -> float:
        """Unigram floor of modality m at factor f, cached; tokens of m only (captions excluded)."""
        if (m, f) not in self.floors:
            self.floors[(m, f)] = self.measure_one(m, f)["floor"]
        return self.floors[(m, f)]

    def measure_one(self, m: str, f: int | None) -> dict:
        from kairos.dataset import _segments_for, unpack_multimodal_data
        from kairos.tokenizer import KairosTokenizer, Modality

        tok, mid = KairosTokenizer(), int(Modality[KEY[m]])
        train, held = self.rows[m]
        train = train[: self.plan["rows"]]
        ids, lens = {"train": [], "held": []}, []
        for split, group in (("train", train), ("held", held)):
            for ex in group:
                enc = tok.encode_multimodal(_segments_for(ex, {m: f} if f else {}))
                lens.append(len(enc["input_ids"]))
                ids[split] += enc["input_ids"][enc["modality_ids"] == mid].tolist()
        dist = (
            math.inf
            if m == "text"
            else statistics.fmean(distortion(m, unpack_multimodal_data(e["data"]), f) for e in train)
        )
        return {
            "modality": m, "factor": f, "tokens_per_row": statistics.fmean(lens), "max_tokens": max(lens),
            "fits_window": max(lens) <= self.base["data"]["max_len"], "distortion_db": dist,
            "floor": unigram_floor(ids["train"], ids["held"], len(tok)),
        }  # fmt: skip

    def measure(self) -> list[dict]:
        """Stage 0, no training: tokens, window fit, distortion and floor for every scale factor in the plan."""
        table = []
        for stage in self.plan["stages"]:
            for m, fs in stage["space"].get("scale", {}).items():
                table += [self.measure_one(m, f) for f in fs if m in self.rows]
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "measure.json").write_text(json.dumps(table, indent=1))
        return table

    def rows_for(self, target: str, overrides: dict) -> tuple[list, list]:
        n = self.plan["rows"]
        if target != "mixed":
            return self.rows[target]
        ratio = int(overrides.get("mix.text_ratio", self.state["overrides"].get("mix.text_ratio", 1)))
        train, held = [], []
        for m, (tr, he) in self.rows.items():
            train += tr[: n * ratio] if m == "text" else tr
            held += he
        return train, held

    def run_one(
        self, stage: str, target: str, overrides: dict, seed: int, steps: int, rows: tuple | None = None
    ) -> dict:
        full = {**self.state["overrides"], **overrides}
        scale = dict(self.state["scale"])
        if "scale" in overrides:
            scale[target] = overrides["scale"]
        name = f"{target}_{tag_of({**full, 'scale': scale})}_s{seed}_n{steps}"
        out = RESULTS / stage / f"{name}.json"
        if out.exists() and (done := json.loads(out.read_text()))["complete"]:
            return done
        if self.deadline - time.time() < 30:
            raise Budget
        t0 = time.time()
        work = Path(self.opts.work) / stage / name
        work.mkdir(parents=True, exist_ok=True)
        cfg = apply_overrides(self.base, full)
        (work / "config.yaml").write_text(yaml.safe_dump(cfg))
        (work / "rows.pkl").write_bytes(pickle.dumps(rows or self.rows_for(target, full)))
        batch = int(
            full.get(
                "data.batch_size",
                self.plan.get("isolated_batch_size", 4) if target != "mixed" else cfg["data"]["batch_size"],
            )
        )
        args = argparse.Namespace(
            command="run", source=self.opts.source, spec=self.opts.spec, config=str(work / "config.yaml"),
            rows=self.plan["rows"], steps=steps, batch_size=batch, lr=float(cfg["train"]["lr"]), seed=seed,
            eval_every=max(1, steps // 10), eval_batches=16, ckpt_every=max(10, steps // 4), progress=True, budget_s=self.deadline - time.time(),
            stop_after=None, work=str(work), out=str(out), data=None,
            modality=None if target == "mixed" else target, scale_factors=json.dumps(scale),
        )  # fmt: skip
        result = lc.run(args)
        if not result["complete"]:
            raise Budget
        result["scale"] = scale
        result["seconds"] = time.time() - t0
        out.write_text(json.dumps(result, indent=1))
        log(f"{stage} {target} {json.dumps(overrides)} seed {seed}: {steps} steps in {result['seconds']:.0f}s")
        return result

    def gain(self, result: dict, target: str) -> float:
        """Floor minus unseen CE, for the target modality or averaged over the modalities of a mixed run."""
        ce = result["log"][-1]["ce"]["heldout"]["by_modality"]
        mods = [target] if target != "mixed" else [m for m in self.rows if KEY[m] in ce]
        return statistics.fmean(self.floor(m, None if m == "text" else result["scale"][m]) - ce[KEY[m]] for m in mods)

    def score(self, stage: str, target: str, overrides: dict, steps: int, bar: tqdm | None = None) -> list[float]:
        gains = []
        for s in range(self.plan["seeds"]):
            gains.append(self.gain(self.run_one(stage, target, overrides, s, steps), target))
            if bar is not None:
                bar.update(1)
                bar.set_postfix(last=f"{gains[-1]:+.3f}")
        return gains

    def bar(self, desc: str, n: int) -> tqdm:
        return tqdm(total=n * self.plan["seeds"], desc=desc, unit="run", dynamic_ncols=True)

    def admissible(self, target: str, overrides: dict) -> bool:
        if "scale" not in overrides:
            return True
        e = self.measure_one(target, overrides["scale"])
        return e["fits_window"] and (target == "lidar" or e["distortion_db"] >= self.opts.min_db)

    def halving(self, stage: str, target: str, cands: list[dict]) -> tuple[dict, int]:
        cands = [c for c in cands if self.admissible(target, c)]
        log(f"{stage} {target}: {len(cands)} admissible candidates x {self.plan['seeds']} seeds")
        steps = self.plan["steps"]
        for rung in range(self.plan["rungs"]):
            with self.bar(f"{stage} {target} rung {rung + 1}/{self.plan['rungs']} ({steps} steps)", len(cands)) as bar:
                scores = {json.dumps(c, sort_keys=True): self.score(stage, target, c, steps, bar) for c in cands}
            ranked = [json.loads(k) for k in keep_half(scores)]
            best = json.dumps(ranked[0], sort_keys=True)
            log(f"{stage} {target} rung {rung + 1}: kept {len(ranked)}/{len(cands)}, best {best} "
                f"gain {statistics.fmean(scores[best]):+.3f}")  # fmt: skip
            if len(ranked) == 1 or rung + 1 == self.plan["rungs"]:
                return ranked[0], steps
            cands, steps = ranked, steps * 2
        raise AssertionError("unreachable")

    def current_of(self, target: str, winner: dict) -> dict:
        cur = {}
        for key, value in winner.items():
            if key == "scale":
                cur[key] = self.state["scale"][target]
            elif key == "model.codec":
                cur[key] = "patch" if self.base["model"].get("codec_mode") == "patch" else "conv8"
            elif key in self.state["overrides"]:
                cur[key] = self.state["overrides"][key]
            elif key.startswith("mix."):
                cur[key] = 1
            else:
                section, name = key.split(".", 1)
                cur[key] = self.base[section].get(name, value)
        return cur

    def run_stage(self, stage: dict) -> dict:
        """Halving per target, then the winner against the current values on a run twice as long; adopt if it wins."""
        name, out = stage["name"], {}
        for target, cands in candidates(stage, self.plan["max_candidates"]).items():
            winner, steps = self.halving(name, target, cands)
            current = self.current_of(target, winner)
            with self.bar(f"{name} {target} confirm ({steps * 2} steps)", 2) as bar:
                new = self.score(f"{name}_confirm", target, winner, steps * 2, bar)
                old = self.score(f"{name}_confirm", target, current, steps * 2, bar)
            spread = statistics.pstdev(new + old) if len(new + old) > 1 else 0.0
            adopt = winner != current and statistics.fmean(new) - statistics.fmean(old) > spread
            chosen = winner if adopt else current
            for key, value in chosen.items():
                if key == "scale":
                    self.state["scale"][target] = value
                else:
                    self.state["overrides"][key] = value
            log(f"{name} {target}: {'ADOPT' if adopt else 'keep'} {json.dumps(chosen)} "
                f"(new {statistics.fmean(new):+.3f} vs current {statistics.fmean(old):+.3f}, std {spread:.3f})")  # fmt: skip
            out[target] = {"winner": winner, "current": current, "gain_new": new, "gain_current": old, "adopt": adopt}
        self.state["stages"][name] = out
        self.state["done"].append(name)
        self.state_path.write_text(json.dumps(self.state, indent=1))
        return out

    def tokenizer(self):
        from kairos.tokenizer import KairosTokenizer

        if not hasattr(self, "_tok"):
            self._tok = KairosTokenizer()
        return self._tok

    def crop_target(self, stage: dict, m: str, factors: list) -> int:
        """Fixed number of tokens, or "coarsest": the modality tokens of the full example at its coarsest factor."""
        if stage["crop_tokens"] != "coarsest":
            return int(stage["crop_tokens"])
        coarse = max(factors) if factors else None
        return modality_tokens(self.rows[m][0][0], m, coarse, self.tokenizer())

    def run_overfit(self, stage: dict) -> dict:
        """Stage 0: each modality memorises one example (train = held-out = that row); CE must collapse."""
        name, out, failed = stage["name"], {}, []
        thr, ratio = stage.get("max_ce", 0.5), stage.get("max_ratio", 0.1)
        variants = [dict(zip(stage["space"], v, strict=True)) for v in itertools.product(*stage["space"].values())]
        only = stage.get("factors") if isinstance(stage.get("factors"), dict) else None
        for m in [m for m in self.rows if only is None or m in only]:
            extra = stage.get("factors", [])
            extra = extra.get(m, []) if isinstance(extra, dict) else extra
            factors = [None] if m == "text" else sorted({self.state["scale"][m], *extra})
            todo = [(v, f) for v in variants for f in factors]
            out[m] = {}
            with self.bar(f"{name} {m} ({stage['steps']} steps)", len(todo)) as bar:
                for v, f in todo:
                    ov = {**v, "data.batch_size": 1, **({"scale": f} if f else {})}
                    row, n_tok = self.rows[m][0][0], None
                    if stage.get("crop_tokens"):
                        target = self.crop_target(stage, m, extra)
                        row, n_tok = crop_row(row, m, f, target, self.tokenizer())
                        ov["mix.crop_tokens"] = target
                    one = ([row], [row])
                    ce = []
                    for seed in range(self.plan["seeds"]):
                        r = self.run_one(name, m, ov, seed, stage["steps"], rows=one)
                        start, end = (r["log"][i]["ce"]["train"]["by_modality"][KEY[m]] for i in (0, -1))
                        ce.append((start, end))
                        bar.update(1)
                    start, end = statistics.fmean(c[0] for c in ce), statistics.fmean(c[1] for c in ce)
                    ok = end < thr or end < ratio * start
                    key = json.dumps({**v, "scale": f}, sort_keys=True)
                    out[m][key] = {"start": start, "end": end, "pass": ok, "tokens": n_tok}
                    log(f"{name} {m} {key}: CE {start:.2f} -> {end:.2f} {'PASS' if ok else 'FAIL'}")
                    if not ok:
                        failed.append(f"{m} {key}")
        self.state["stages"][name] = out
        self.state["done"].append(name)
        self.state_path.write_text(json.dumps(self.state, indent=1))
        if failed and stage.get("stop_on_fail", True):
            log(f"{len(failed)} variant(s) cannot memorise one example; check them, then rerun to continue anyway")
            raise Stop
        return out

    def run(self, only: str | None) -> None:
        RESULTS.mkdir(parents=True, exist_ok=True)
        for stage in self.plan["stages"]:
            if (only and stage["name"] != only) or (not only and stage["name"] in self.state["done"]):
                continue
            log(f"=== stage {stage['name']} ({stage['mode']}) ===")
            if stage["mode"] == "overfit":
                self.run_overfit(stage)
            else:
                self.run_stage(stage)
            (RESULTS / "report.md").write_text(report(self.state) + "\n")
        (RESULTS / "report.md").write_text(report(self.state) + "\n")


def report(state: dict) -> str:
    fit = ["| Modality | Variant | Tokens | CE start | CE end | Memorised |", "|---|---|---:|---:|---:|---|"]
    for stage, targets in state["stages"].items():
        for target, r in targets.items():
            if "winner" not in r:
                fit += [
                    f"| {target} | {k} | {v.get('tokens') or ''} | {v['start']:.2f} | {v['end']:.2f} | {'yes' if v['pass'] else 'NO'} |"
                    for k, v in r.items()
                ]
    lines = [
        "| Stage | Target | Winner | Gain winner | Current | Gain current | Adopted |",
        "|---|---|---|---:|---|---:|---|",
    ]
    for stage, targets in state["stages"].items():
        for target, r in targets.items():
            if "winner" not in r:
                continue
            lines.append(
                f"| {stage} | {target} | {json.dumps(r['winner'])} | {statistics.fmean(r['gain_new']):+.3f} "
                f"| {json.dumps(r['current'])} | {statistics.fmean(r['gain_current']):+.3f} | {'yes' if r['adopt'] else 'no'} |"
            )
    if len(lines) == 2:
        lines = []
    if len(fit) > 2:
        lines = fit + [""] + lines
    lines += ["", f"Retained: {json.dumps(state['overrides'])}, scale factors {json.dumps(state['scale'])}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["measure", "run", "report"])
    p.add_argument("--plan", default=str(ROOT / "configs" / "explore.yaml"))
    p.add_argument("--stage", default=None, help="run only this stage (default: every stage not done yet)")
    p.add_argument("--source", choices=["synthetic", "hf"], default="hf")
    p.add_argument("--spec", default=str(ROOT / "configs" / "pretrain_real.yaml"))
    p.add_argument("--config", default=str(ROOT / "configs" / "pretrain_real.yaml"))
    p.add_argument("--min-db", type=float, default=-math.inf, help="distortion budget in dB (PSNR/SNR), off by default")
    p.add_argument("--budget-s", type=float, default=0, help="0 = no limit; else stop and rerun to resume")
    p.add_argument("--work", default=str(Path.home() / ".cache" / "kairos_explore"))
    p.add_argument("--results", default=None, help="output directory (state, logs, report)")
    p.add_argument("--set", action="append", default=[], help="plan override, e.g. --set seeds=5")
    opts = p.parse_args(argv)
    if opts.results:
        global RESULTS
        RESULTS = Path(opts.results)
    plan = yaml.safe_load(Path(opts.plan).read_text())
    for item in opts.set:
        key, value = item.split("=", 1)
        plan[key] = yaml.safe_load(value)
    if opts.command == "report":
        print(report(json.loads((RESULTS / "state.json").read_text())))
        return
    line, gpu = device_report()
    log(line)
    if not gpu:
        log("AMD GPU? run `make explore ROCM=1` or `uv sync --extra rocm --no-group cuda` first")
    explorer = Explorer(opts, plan)
    if opts.command == "measure":
        for e in explorer.measure():
            print(f"{e['modality']:>14} x{e['factor']}: {e['tokens_per_row']:.0f} tok/row, "
                  f"fits {e['fits_window']}, {e['distortion_db']:.1f} dB, floor {e['floor']:.2f}")  # fmt: skip
        return
    try:
        explorer.measure()
        explorer.run(opts.stage)
    except Budget:
        log("budget reached; rerun the same command to resume")
        return
    except Stop:
        return
    print(report(explorer.state))


if __name__ == "__main__":
    main()
