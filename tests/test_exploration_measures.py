import math
import sys
from pathlib import Path

import numpy as np
import pytest

from kairos.dataset import pack_multimodal_data

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from exploration import measures as ms


def test_unigram_floor_is_lower_for_predictable_tokens():
    assert (
        ms.unigram_floor([1] * 20, [1] * 4, 8) < ms.unigram_floor([1, 2, 3, 4], [1, 2, 3, 4], 8) <= math.log(8) + 1e-9
    )


def test_distortion_is_infinite_at_factor_one_and_falls_with_coarser_factors():
    pytest.importorskip("torch")
    img = np.random.default_rng(0).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    assert ms.distortion("image_caption", {"image": img}, 1) == math.inf
    sig = np.sin(np.linspace(0, 6, 256)).astype(np.float32)
    assert ms.distortion("audio_caption", {"audio": sig}, 2) > ms.distortion("audio_caption", {"audio": sig}, 16)


def test_crop_row_reaches_the_target_modality_tokens_at_every_factor():
    from kairos.tokenizer import KairosTokenizer

    tok = KairosTokenizer()
    rng = np.random.default_rng(0)
    audio = {"modality": "audio_caption", "caption": "a sound", "source": "t", "meta": {},
             "data": pack_multimodal_data({"audio": rng.standard_normal(4000).astype(np.float32)})}  # fmt: skip
    target = ms.modality_tokens(audio, "audio_caption", 32, tok)
    for f in (8, 16, 32):
        row, n = ms.crop_row(audio, "audio_caption", f, target, tok)
        assert abs(n - target) <= 0.15 * target and n == ms.modality_tokens(row, "audio_caption", f, tok)


def test_crop_row_leaves_a_shorter_row_unchanged_and_crops_text_and_images():
    from kairos.tokenizer import KairosTokenizer

    tok = KairosTokenizer()
    text = {"modality": "text", "text": "abcdefghij" * 40}
    assert ms.crop_row(text, "text", None, 10_000, tok)[0] is text
    cut, n = ms.crop_row(text, "text", None, 100, tok)
    assert len(cut["text"]) < 400 and abs(n - 100) <= 12
    img = {"modality": "image_caption", "caption": "x", "source": "t", "meta": {},
           "data": pack_multimodal_data({"image": np.zeros((32, 32, 3), np.uint8)})}  # fmt: skip
    _small, m = ms.crop_row(img, "image_caption", 1, ms.modality_tokens(img, "image_caption", 4, tok), tok)
    assert m < ms.modality_tokens(img, "image_caption", 1, tok)
