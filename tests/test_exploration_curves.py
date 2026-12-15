import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from exploration import curves


def _run(modality: str, factor: int, ce: list[float], complete: bool = True) -> dict:
    key = {"audio_caption": "AUDIO", "image_caption": "IMAGE"}[modality]
    log = [{"step": 30 * i, "ce": {"train": {"by_modality": {key: v}}}} for i, v in enumerate(ce)]
    return {"complete": complete, "scale": {modality: factor}, "log": log}


def test_curve_matrix_has_one_row_per_modality_and_nan_when_missing():
    log = [
        {"step": 0, "ce": {"train": {"by_modality": {"TEXT": 5.0, "IMAGE": 5.5}}}},
        {"step": 25, "ce": {"train": {"by_modality": {"TEXT": 3.0}}}},
    ]
    mat, steps = curves.curve_matrix(log, "train", ["TEXT", "IMAGE"])
    assert steps == [0, 25] and mat.shape == (2, 2) and mat[0, 1] == 3.0 and np.isnan(mat[1, 1])


def test_load_runs_orders_by_modality_then_factor_and_skips_incomplete_runs(tmp_path):
    for name, run in {
        "audio_caption_a_s0_n300.json": _run("audio_caption", 64, [5.0, 1.0]),
        "audio_caption_b_s0_n300.json": _run("audio_caption", 8, [5.0, 2.0]),
        "audio_caption_c_s0_n300.json": _run("audio_caption", 16, [5.0], complete=False),
        "image_caption_d_s0_n300.json": _run("image_caption", 2, [5.0, 3.0]),
    }.items():
        (tmp_path / name).write_text(json.dumps(run))
    runs = curves.load_runs([str(p) for p in sorted(tmp_path.glob("*.json"))])
    assert [r["label"] for r in runs] == ["Image 2", "Audio 8", "Audio 64"]


def test_steps_to_fraction_returns_the_first_evaluated_step_or_none():
    ce = np.array([5.0, 3.0, 2.4, 0.4, 0.1])
    steps = [0, 30, 60, 90, 120]
    assert curves.steps_to_fraction(steps, ce, 0.5) == 60 and curves.steps_to_fraction(steps, ce, 0.1) == 90
    assert curves.steps_to_fraction(steps, ce, 0.01) is None


def test_convergence_table_groups_by_modality_and_factor():
    runs = [{"modality": "audio_caption", "factor": 8, "steps": [0, 30, 60], "ce": np.array([5.0, 2.0, 0.4])}]
    assert curves.convergence_table(runs) == {"audio_caption": {8: {"half": 30, "tenth": 60}}}
