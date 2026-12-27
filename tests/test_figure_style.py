import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from exploration.style import run_label


def test_run_label_is_readable_and_falls_back_to_the_folder_name():
    assert run_label("pilot-mae-transition-diffusion") == "curriculum"
    assert run_label("other-run") == "other-run"
