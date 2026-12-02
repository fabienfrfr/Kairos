import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(_ROOT / "scripts"))
_SPEC = importlib.util.spec_from_file_location("learning_curves", _ROOT / "scripts" / "learning_curves.py")
lc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(lc)


def _args(tmp_path, name, **kw):
    base = {
        "command": "run",
        "source": "synthetic",
        "spec": None,
        "config": str(_ROOT / "configs" / "pretrain_real.yaml"),
        "rows": 2,
        "steps": 4,
        "batch_size": 2,
        "lr": 0.008,
        "seed": 0,
        "eval_every": 2,
        "eval_batches": 50,
        "ckpt_every": 2,
        "budget_s": 10**6,
        "stop_after": None,
        "work": str(tmp_path / name),
        "out": str(tmp_path / f"{name}.json"),
        "data": None,
    }
    return argparse.Namespace(**{**base, **kw})


def test_split_rows_gives_disjoint_training_and_heldout_rows_per_modality():
    examples = [{"modality": m, "id": i} for m in ("text", "lidar") for i in range(6)]
    train, held = lc.split_rows(examples, 2)
    assert [(r["modality"], r["id"]) for r in train] == [("text", 0), ("text", 1), ("lidar", 0), ("lidar", 1)]
    assert [(r["modality"], r["id"]) for r in held] == [("text", 2), ("text", 3), ("lidar", 2), ("lidar", 3)]


def test_batch_indices_are_deterministic_cover_each_epoch_and_change_between_epochs():
    n, bs = 10, 4
    first = [lc.batch_indices(n, bs, s, 0) for s in (0, 1)]
    assert first == [lc.batch_indices(n, bs, s, 0) for s in (0, 1)]
    assert len(set(first[0] + first[1])) == 8 and all(0 <= i < n for i in first[0] + first[1])
    assert [lc.batch_indices(n, bs, s, 0) for s in (2, 3)] != first
    assert lc.batch_indices(n, bs, 0, 1) != first[0]


def test_plot_writes_a_pdf_from_a_results_file(tmp_path):
    pytest.importorskip("matplotlib")
    row = lambda step, v: {
        "step": step,
        "ce": {s: {"all": v, "by_modality": {"TEXT": v, "IMAGE": v + 0.1}} for s in ("train", "heldout")},
    }
    data = tmp_path / "curves.json"
    data.write_text(json.dumps({"log": [row(0, 5.6), row(20, 4.0), row(40, 3.0)]}))
    out = tmp_path / "fig.pdf"
    lc.plot(str(data), str(out))
    assert out.read_bytes().startswith(b"%PDF") and out.stat().st_size > 2000


@pytest.mark.integration
def test_an_interrupted_and_resumed_run_matches_an_uninterrupted_one(tmp_path):
    full = lc.run(_args(tmp_path, "full"))
    assert full["complete"] and [r["step"] for r in full["log"]] == [0, 2, 4]
    part = lc.run(_args(tmp_path, "part", stop_after=2))
    assert not part["complete"] and part["step"] == 2
    resumed = lc.run(_args(tmp_path, "part"))
    assert resumed["complete"] and [r["step"] for r in resumed["log"]] == [0, 2, 4]
    # a resume matches an uninterrupted run up to float rounding (about 1e-7 relative), not bit for bit
    for a, b in zip(resumed["log"], full["log"], strict=True):
        for split in ("train", "heldout"):
            assert a["ce"][split]["all"] == pytest.approx(b["ce"][split]["all"], rel=1e-4)
            for name, value in b["ce"][split]["by_modality"].items():
                assert a["ce"][split]["by_modality"][name] == pytest.approx(value, rel=1e-4)
    assert resumed["log"][-1]["train_loss"] == pytest.approx(full["log"][-1]["train_loss"], rel=1e-4)


def test_missing_modalities_flags_a_truncated_heldout_evaluation():
    full = {"train": {"by_modality": {"TEXT": 1, "LIDAR": 1}}, "heldout": {"by_modality": {"TEXT": 1, "LIDAR": 1}}}
    cut = {"train": {"by_modality": {"TEXT": 1, "LIDAR": 1}}, "heldout": {"by_modality": {"TEXT": 1}}}
    assert lc.missing_modalities(full) == [] and lc.missing_modalities(cut) == ["LIDAR"]


def test_learning_curve_results_reproduce_the_numbers_quoted_in_the_paper():
    results = _ROOT / "docs" / "experiments" / "results"
    tex = (_ROOT / "docs" / "paper" / "kairos_paper.tex").read_text(encoding="utf-8")
    main = json.loads((results / "learning_curves_real.json").read_text())
    replicate = json.loads((results / "learning_curves_real_replicate.json").read_text())
    assert main["complete"] and main["log"][-1]["step"] == 400 and replicate["log"][-1]["step"] == 400
    last, other = main["log"][-1], replicate["log"][-1]
    for name in ("TEXT", "IMAGE", "VIDEO", "AUDIO", "LIDAR", "CONTROL"):
        row = (
            f"{name.capitalize()} & {main['modality_token_share'][name] * 100:.0f}\\% & {last['ce']['train']['by_modality'][name]:.2f}"
            f" & {last['ce']['heldout']['by_modality'][name]:.2f} & {other['ce']['train']['by_modality'][name]:.2f}"
        )
        assert row in tex, row
    assert f"{last['ce']['train']['all']:.2f} and {last['ce']['heldout']['all']:.2f}" in tex
    gaps = {
        n: last["ce"]["heldout"]["by_modality"][n] - last["ce"]["train"]["by_modality"][n]
        for n in last["ce"]["train"]["by_modality"]
    }
    assert round(-gaps["IMAGE"], 2) == 0.32 and round(gaps["LIDAR"], 2) == 0.09  # the two exceptions named in the text
    assert all(round(g, 2) <= 0.0 for n, g in gaps.items() if n != "LIDAR")
    runs = [
        abs(other["ce"]["train"]["by_modality"][n] - last["ce"]["train"]["by_modality"][n])
        for n in ("TEXT", "IMAGE", "VIDEO")
    ]
    assert max(runs) < 0.02  # the "agree within 0.02" claim
