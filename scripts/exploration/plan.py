"""Search planning: candidate generation, successive-halving selection and config overrides."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import random
import statistics

CODECS = {"conv8": {"codec_mode": "conv", "codec_conv_channels_per_group": 8}, "patch": {"codec_mode": "patch"}}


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


def overfit_modalities(stage: dict, available: list[str]) -> list[str]:
    """Modalities an overfit stage runs on: its `modalities`, else the keys of a `factors` map, else all."""
    factors = stage.get("factors")
    wanted = stage.get("modalities") or (list(factors) if isinstance(factors, dict) else None)
    return [m for m in available if wanted is None or m in wanted]


def overfit_factors(stage: dict, modality: str, current: int | None) -> list[int | None]:
    """Scale factors of an overfit stage for one modality; text has none, `only_listed` drops the current one."""
    if modality == "text":
        return [None]
    listed = stage.get("factors", [])
    listed = listed.get(modality, []) if isinstance(listed, dict) else listed
    return sorted({*([] if stage.get("only_listed") else [current]), *listed})
