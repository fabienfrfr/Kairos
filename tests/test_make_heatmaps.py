import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import make_heatmaps as hm


def test_curve_matrix_has_one_row_per_modality_and_nan_when_missing():
    log = [
        {"step": 0, "ce": {"train": {"by_modality": {"TEXT": 5.0, "IMAGE": 5.5}}}},
        {"step": 25, "ce": {"train": {"by_modality": {"TEXT": 3.0}}}},
    ]
    mat, steps = hm.curve_matrix(log, "train", ["TEXT", "IMAGE"])
    assert steps == [0, 25] and mat.shape == (2, 2) and mat[0, 1] == 3.0 and np.isnan(mat[1, 1])


def test_grid_rows_orders_by_modality_then_factor_and_skips_incomplete_runs(tmp_path):
    def write(name, factor, complete=True):
        run = {
            "complete": complete,
            "scale": {"audio_caption": factor},
            "log": [{"ce": {"train": {"by_modality": {"AUDIO": 5.0 - factor}}}}],
        }
        (tmp_path / name).write_text(json.dumps(run))

    write("audio_caption_a_s0_n300.json", 64)
    write("audio_caption_b_s0_n300.json", 8)
    write("audio_caption_c_s0_n300.json", 16, complete=False)
    labels = [label for label, _ in hm.grid_rows([str(p) for p in sorted(tmp_path.glob("*.json"))])]
    assert labels == ["Audio 8", "Audio 64"]


def test_plot_curves_writes_a_pdf(tmp_path):
    pytest.importorskip("matplotlib")
    hm.plot_curves(hm.RES / "learning_curves_real.json", tmp_path / "f.pdf")
    assert (tmp_path / "f.pdf").stat().st_size > 1000
