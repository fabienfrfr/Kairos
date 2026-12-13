import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import explore as ex

from kairos.dataset import pack_multimodal_data as ex_pack


def test_unigram_floor_is_lower_for_predictable_tokens():
    assert (
        ex.unigram_floor([1] * 20, [1] * 4, 8) < ex.unigram_floor([1, 2, 3, 4], [1, 2, 3, 4], 8) <= math.log(8) + 1e-9
    )


def test_keep_half_ranks_by_mean_gain_and_rounds_up():
    scores = {"a": [0.1, 0.3], "b": [0.5, 0.5], "c": [-0.2, 0.0]}
    assert ex.keep_half(scores) == ["b", "a"] and ex.keep_half({"a": [0.0]}) == ["a"]


def test_candidates_cross_the_space_per_target_and_subsample():
    mixed = ex.candidates({"mode": "mixed", "space": {"train.lr": [1, 2], "data.batch_size": [8, 16]}}, 16)
    assert len(mixed["mixed"]) == 4
    iso = ex.candidates(
        {"mode": "isolated", "space": {"scale": {"lidar": [1, 2, 4]}, "model.codec": ["conv8", "patch"]}}, 4
    )
    assert list(iso) == ["lidar"] and len(iso["lidar"]) == 4 and {"scale", "model.codec"} <= set(iso["lidar"][0])


def test_apply_overrides_sets_dotted_keys_and_expands_the_codec():
    base = {"model": {"codec_mode": "conv"}, "train": {"lr": 0.008}}
    cfg = ex.apply_overrides(base, {"train.lr": 0.001, "model.codec": "patch", "scale": 4, "mix.text_ratio": 2})
    assert cfg == {"model": {"codec_mode": "patch"}, "train": {"lr": 0.001}} and base["train"]["lr"] == 0.008


def test_distortion_is_infinite_at_factor_one_and_falls_with_coarser_factors():
    pytest.importorskip("torch")
    img = np.random.default_rng(0).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    assert ex.distortion("image_caption", {"image": img}, 1) == math.inf
    sig = np.sin(np.linspace(0, 6, 256)).astype(np.float32)
    assert ex.distortion("audio_caption", {"audio": sig}, 2) > ex.distortion("audio_caption", {"audio": sig}, 16)


def test_explore_plan_covers_every_stage_in_order():
    import yaml

    plan = yaml.safe_load((Path(__file__).parents[1] / "configs" / "explore.yaml").read_text())
    assert [s["name"] for s in plan["stages"]] == ["overfit", "noise", "scale", "optim", "mixture", "capacity"]


def test_log_prints_and_appends_a_timestamped_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ex, "RESULTS", tmp_path)
    ex.log("stage noise")
    ex.log("done")
    lines = (tmp_path / "explore.log").read_text().splitlines()
    assert len(lines) == 2 and lines[0].endswith("stage noise") and lines[0].startswith("[")
    assert "done" in capsys.readouterr().out


def test_device_report_names_the_build_and_whether_a_gpu_is_visible():
    torch = pytest.importorskip("torch")
    line, gpu = ex.device_report()
    assert line.startswith(f"torch {torch.__version__}") and gpu == torch.cuda.is_available()


def test_report_lists_the_overfit_check_before_the_search():
    state = {
        "overrides": {}, "scale": {"lidar": 4}, "done": ["overfit"],
        "stages": {
            "overfit": {"lidar": {'{"scale": 4}': {"start": 5.7, "end": 0.3, "pass": True}}},
            "noise": {"mixed": {"winner": {}, "current": {}, "gain_new": [0.1], "gain_current": [0.0], "adopt": False}},
        },
    }  # fmt: skip
    text = ex.report(state)
    assert '| lidar | {"scale": 4} |  | 5.70 | 0.30 | yes |' in text and text.index("Memorised") < text.index("Winner")


def test_report_without_search_stage_shows_only_the_overfit_table():
    state = {
        "overrides": {},
        "scale": {},
        "done": [],
        "stages": {"o": {"lidar": {"{}": {"start": 5.7, "end": 5.0, "pass": False}}}},
    }
    assert "Winner" not in ex.report(state) and "| NO |" in ex.report(state)


def test_crop_row_reaches_the_target_modality_tokens_at_every_factor():
    from kairos.tokenizer import KairosTokenizer

    tok = KairosTokenizer()
    rng = np.random.default_rng(0)
    audio = {"modality": "audio_caption", "caption": "a sound", "source": "t", "meta": {},
             "data": ex_pack({"audio": rng.standard_normal(4000).astype(np.float32)})}  # fmt: skip
    target = ex.modality_tokens(audio, "audio_caption", 32, tok)
    for f in (8, 16, 32):
        row, n = ex.crop_row(audio, "audio_caption", f, target, tok)
        assert abs(n - target) <= 0.15 * target and n == ex.modality_tokens(row, "audio_caption", f, tok)


def test_crop_row_leaves_a_shorter_row_unchanged_and_crops_text_and_images():
    from kairos.tokenizer import KairosTokenizer

    tok = KairosTokenizer()
    text = {"modality": "text", "text": "abcdefghij" * 40}
    assert ex.crop_row(text, "text", None, 10_000, tok)[0] is text
    cut, n = ex.crop_row(text, "text", None, 100, tok)
    assert len(cut["text"]) < 400 and abs(n - 100) <= 12
    img = {"modality": "image_caption", "caption": "x", "source": "t", "meta": {},
           "data": ex_pack({"image": np.zeros((32, 32, 3), np.uint8)})}  # fmt: skip
    _small, m = ex.crop_row(img, "image_caption", 1, ex.modality_tokens(img, "image_caption", 4, tok), tok)
    assert m < ex.modality_tokens(img, "image_caption", 1, tok)


def test_overfit_plan_has_an_equal_length_scale_stage_with_the_extended_control_grid():
    import yaml

    plan = yaml.safe_load((Path(__file__).parents[1] / "configs" / "overfit.yaml").read_text())
    stages = {s["name"]: s for s in plan["stages"]}
    assert stages["scale_equal"]["crop_tokens"] == "coarsest" and stages["scale"]["factors"]["control"][-2:] == [32, 64]
