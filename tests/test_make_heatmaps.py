import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "experiments"))
import make_heatmaps as hm


def test_grid_matrix_aligns_runs_on_the_labels_and_pads_missing_ones_with_nan():
    runs = [{"label": "Audio 8", "ce": np.array([5.0, 3.0, 1.0])}]
    mat = hm.grid_matrix(runs, ["Audio 8", "Audio 64"], width=4)
    assert mat.shape == (2, 4) and mat[0, 2] == 1.0 and np.isnan(mat[0, 3]) and np.isnan(mat[1]).all()


def test_plot_grid_writes_a_pdf(tmp_path):
    pytest.importorskip("matplotlib")
    runs = [{"label": f"Audio {f}", "ce": np.linspace(5.7, 0.05, 11)} for f in (8, 64)]
    hm.plot_grid(runs, runs, tmp_path / "f.pdf")
    assert (tmp_path / "f.pdf").stat().st_size > 1000
