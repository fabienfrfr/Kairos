"""Measures on one example, without training: distortion of a scale factor, token counts, cropping, unigram floor."""

from __future__ import annotations

import math

import numpy as np

from .modalities import KEY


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


def token_entropy(ids: list[int]) -> float:
    """Entropy (nats per token) of the unigram distribution of a token list."""
    p = np.bincount(np.asarray(ids, dtype=np.int64)).astype(np.float64)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log(p)).sum())


def n_windows(tokens: int, max_len: int) -> int:
    """Number of consecutive context windows an example of this many tokens spans."""
    return max(1, math.ceil(tokens / max_len))
