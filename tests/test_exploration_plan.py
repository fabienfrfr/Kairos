import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from exploration import plan as pl


def test_keep_half_ranks_by_mean_gain_and_rounds_up():
    scores = {"a": [0.1, 0.3], "b": [0.5, 0.5], "c": [-0.2, 0.0]}
    assert pl.keep_half(scores) == ["b", "a"] and pl.keep_half({"a": [0.0]}) == ["a"]


def test_candidates_cross_the_space_per_target_and_subsample():
    mixed = pl.candidates({"mode": "mixed", "space": {"train.lr": [1, 2], "data.batch_size": [8, 16]}}, 16)
    assert len(mixed["mixed"]) == 4
    iso = pl.candidates(
        {"mode": "isolated", "space": {"scale": {"lidar": [1, 2, 4]}, "model.codec": ["conv8", "patch"]}}, 4
    )
    assert list(iso) == ["lidar"] and len(iso["lidar"]) == 4 and {"scale", "model.codec"} <= set(iso["lidar"][0])


def test_apply_overrides_sets_dotted_keys_and_expands_the_codec():
    base = {"model": {"codec_mode": "conv"}, "train": {"lr": 0.008}}
    cfg = pl.apply_overrides(base, {"train.lr": 0.001, "model.codec": "patch", "scale": 4, "mix.text_ratio": 2})
    assert cfg == {"model": {"codec_mode": "patch"}, "train": {"lr": 0.001}} and base["train"]["lr"] == 0.008


def test_overfit_modalities_follow_modalities_then_the_factor_map_then_everything():
    rows = ["text", "image_caption", "audio_caption"]
    assert pl.overfit_modalities({"modalities": ["text"]}, rows) == ["text"]
    assert pl.overfit_modalities({"factors": {"audio_caption": [8]}}, rows) == ["audio_caption"]
    assert pl.overfit_modalities({"factors": [1]}, rows) == rows


def test_overfit_factors_skip_text_and_honour_only_listed():
    assert pl.overfit_factors({"factors": [1]}, "text", None) == [None]
    assert pl.overfit_factors({"factors": [1, 4]}, "image_caption", 2) == [1, 2, 4]
    assert pl.overfit_factors({"factors": {"audio_caption": [16]}, "only_listed": True}, "audio_caption", 32) == [16]
    assert pl.overfit_factors({}, "control", 8) == [8]
