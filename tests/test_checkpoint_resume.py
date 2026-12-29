"""An interrupted `overfit_test` resumes from its checkpoint and leaves nothing on disk once complete."""

from pathlib import Path

import pytest

from kairos.cli import build_pipeline

CONFIG = Path(__file__).parents[1] / "configs" / "ablations" / "baseline.yaml"


def losses(checkpoint=None, stop_at=None):
    pipe = build_pipeline(CONFIG, ["data.max_len=64", "model.n_layers=1"])

    def interrupt(step):
        if step == stop_at:
            raise KeyboardInterrupt

    logs = pipe.overfit_test(
        n_examples=4, steps=12, seed=0, mask_p_max=1.0, mask_reweight=True,
        checkpoint=checkpoint, checkpoint_every=5, freeze_callback=interrupt,
    )  # fmt: skip
    return [row["loss"] for row in logs]


def test_resumed_run_matches_an_uninterrupted_one_and_removes_its_checkpoint(tmp_path):
    checkpoint = tmp_path / "run.pt"
    with pytest.raises(KeyboardInterrupt):
        losses(checkpoint, stop_at=8)
    assert checkpoint.exists()
    resumed = losses(checkpoint)
    assert len(resumed) == 12
    assert resumed == pytest.approx(losses(), abs=1e-3)
    assert not list(tmp_path.iterdir())
