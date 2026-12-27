import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "experiments"))
import overfit_report as rep
from exploration.curves import convergence_table, load_runs


def test_speed_tabular_has_one_row_per_modality_padded_to_six_columns_and_marks_unreached():
    table = {
        "audio_caption": {8: {"half": 60, "tenth": None}, 64: {"half": 30, "tenth": 90}},
        "image_caption": {1: {"half": 30, "tenth": 60}},
    }
    lines = rep.speed_tabular(table).splitlines()
    rows = [ln for ln in lines if ln.startswith(("Image", "Audio"))]
    assert rows[0].startswith("Image & 1: 30/60") and rows[1].startswith("Audio & 8: 60/-- & 64: 30/90")
    assert all(ln.count("&") == 6 for ln in rows)


def test_paper_speed_table_is_the_one_generated_from_the_saved_runs():
    paths = sorted(glob.glob(str(rep.OVERFIT / "scale_equal" / "*_s0_n300.json")))
    assert paths and rep.TABLE.read_text() == rep.speed_tabular(convergence_table(load_runs(paths)))
