"""Metrics for the paper: an append-only log that survives a crash, plain cross-entropy by modality, unigram floors.

`MetricsLog` writes one JSON object per line to <run_dir>/metrics.jsonl: `start` (config, data), `step` (loss, lr, tokens, time),
`eval` (plain cross-entropy by modality on training windows and on unseen rows, with the unigram floors), `resume`, `end`.
A resumed run appends to the same file, so a step recomputed after a crash appears twice: keep the last record of each step.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch


class MetricsLog:
    def __init__(self, path: Path | None):
        self.path = Path(path) if path is not None else None
        self._file = None

    def _write(self, record: dict) -> None:
        if self.path is None:
            return
        if self._file is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("a", encoding="utf-8")
        self._file.write(json.dumps({"time": time.time(), **record}) + "\n")
        self._file.flush()

    def event(self, kind: str, **fields) -> None:
        self._write({"event": kind, **fields})

    def step(self, step: int, epoch: int, loss: float, lr: float, tokens: int, **extra) -> None:
        self._write({"event": "step", "step": step, "epoch": epoch, "loss": loss, "lr": lr, "tokens": tokens, **extra})

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


def read_metrics(path: Path) -> list[dict]:
    """The records of a metrics file; a truncated last line (a crash while writing) is ignored."""
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def last_record_per_step(records: list[dict]) -> list[dict]:
    """Step records in step order, keeping only the last of a step recomputed after a resume."""
    latest = {r["step"]: r for r in records if r.get("event") == "step"}
    return [latest[s] for s in sorted(latest)]


def plain_ce_by_modality(pipe, loader, max_batches: int = 4, seed: int = 0) -> dict:
    """Plain CE on noised tokens (linear path, p ~ U(0, 1), no 1/p weight): overall and per modality, on seeded masks.

    The global random state is restored afterwards, so measuring does not change what training would have drawn.
    """
    from .tokenizer import Modality
    from .trainer import compute_masked_diffusion_losses, make_diffusion_mask

    losses, mods = [], []
    was_training = pipe.model.training
    pipe.model.eval()
    try:
        with torch.random.fork_rng(), torch.no_grad():
            torch.manual_seed(seed)
            for i, batch in enumerate(loader):
                if i >= max_batches:
                    break
                batch = {k: v.to(pipe.device) for k, v in batch.items()}
                x0, modality = batch["input_ids"], batch["modality_ids"]
                noise_mask, p = make_diffusion_mask(x0, batch["prompt_len"], batch.get("mask"))
                with pipe._autocast():
                    per_token, _, _, _ = compute_masked_diffusion_losses(
                        pipe.model, x0, noise_mask, p, modality, reweight=False, noise_kind=pipe.hf_trainer.noise_kind
                    )
                losses.append(per_token.float().flatten())
                mods.append(modality[noise_mask].flatten())
    finally:
        pipe.model.train(was_training)
    if not losses:
        return {"all": float("nan"), "by_modality": {}}
    loss, mod = torch.cat(losses), torch.cat(mods)
    by = {Modality(m).name: loss[mod == m].mean().item() for m in mod.unique().tolist() if (mod == m).any()}
    return {"all": loss.mean().item(), "by_modality": by}


def window_tokens(dataset, n: int, seed: int = 0) -> dict[int, list[int]]:
    """Real (non-pad) token ids per modality id from up to `n` windows picked with a fixed seed (no collation, no loader)."""
    size = len(dataset)
    order = torch.randperm(size, generator=torch.Generator().manual_seed(seed))[: min(n, size)].tolist()
    out: dict[int, list[int]] = {}
    for i in order:
        item = dataset[i]
        keep = item["mask"].bool()
        for m, t in zip(item["modality_ids"][keep].tolist(), item["input_ids"][keep].tolist(), strict=True):
            out.setdefault(m, []).append(t)
    return out


def unigram_floor(train_ids: list[int], test_ids: list[int], vocab_size: int) -> float:
    """Mean negative log-likelihood of `test_ids` under a Laplace-smoothed unigram fitted on `train_ids`."""
    counts = torch.ones(vocab_size, dtype=torch.float64)
    counts += torch.tensor(train_ids, dtype=torch.long).bincount(minlength=vocab_size).double() if train_ids else 0
    logp = (counts / counts.sum()).log()
    return float(-logp[torch.tensor(test_ids, dtype=torch.long)].mean()) if test_ids else math.nan


def unigram_floors(train_dataset, eval_dataset, vocab_size: int, n: int = 2000, seed: int = 0) -> dict[str, dict]:
    """Per modality: the unigram floor (fitted on `n` training windows, scored on unseen windows) and ln(vocab)."""
    from .tokenizer import Modality

    train, held = window_tokens(train_dataset, n, seed), window_tokens(eval_dataset, n, seed)
    return {
        Modality(m).name: {
            "floor": unigram_floor(train[m], held[m], vocab_size),
            "train_tokens": len(train[m]),
            "heldout_tokens": len(held[m]),
        }
        for m in held
        if m in train
    }
