import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "experiments"))
import run_stride_sweep as sweep


def _run(step, complete=True):
    ce = lambda value: {"by_modality": {"AUDIO": value}}
    log = [{"step": s, "ce": {"train": ce(v), "heldout": ce(v + 1)}} for s, v in ((0, 5.0), (step, 0.5))]
    return {
        "complete": complete,
        "step": step,
        "log": log,
        "config": {"out": "x/audio_caption_p9_seed0.json"},
        "unigram_floor": {"AUDIO": 4.0},
        "params": {"total": 10},
    }


def test_a_truncated_smoke_test_is_not_finished(tmp_path):
    out = tmp_path / "run.json"
    assert not sweep.is_finished(out, 600)
    out.write_text(json.dumps(_run(40)))
    assert not sweep.is_finished(out, 600)
    assert sweep.is_finished(out, 40)


def test_report_lists_only_finished_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "RESULTS", tmp_path)
    (tmp_path / "audio_caption_p9_seed0.json").write_text(json.dumps(_run(600)))
    (tmp_path / "audio_caption_p3_seed0.json").write_text(json.dumps(_run(40)))
    rows = sweep.report().splitlines()[2:]
    assert rows == ["| audio_caption | 9 | 0 | 0.50 | 600 | 1.50 | 1.50 | 4.00 | 10 |"]


def test_single_scale_routes_every_modality_to_the_backbone():
    import torch

    from kairos.modeling import KairosScaleRouter
    from kairos.tokenizer import Modality

    router = KairosScaleRouter(sweep.stride_overrides(9)["model.modality_scales"])
    for modality in Modality:
        assert router.build_active_mask(torch.full((1, 18), int(modality)), 2, 0).all(), modality.name
