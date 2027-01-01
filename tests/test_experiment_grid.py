"""`configs/experiments.yaml` expands to valid, uniquely named runs that follow the training config."""

import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "experiments"))

import run_grid


def test_every_experiment_expands_to_unique_runs():
    spec = run_grid.load_spec()
    for name in spec["experiments"]:
        runs = run_grid.expand(spec, name)
        assert runs and len({run["name"] for run in runs}) == len(runs), name


def test_runs_inherit_the_training_config_and_their_hash_follows_it():
    spec = run_grid.load_spec()
    train = yaml.safe_load((run_grid.ROOT / "configs" / spec["base"]).read_text())
    run = run_grid.expand(spec, "tables")[0]
    assert run["config"]["train"]["lr"] == train["train"]["lr"]
    assert run["config"]["model"]["tie_word_embeddings"] == train["model"]["tie_word_embeddings"]
    spec["experiments"]["tables"]["set"] = {"train.lr": 0.001}
    assert run_grid.expand(spec, "tables")[0]["hash"] != run["hash"]


def test_a_misspelled_setting_is_refused():
    spec = run_grid.load_spec()
    spec["experiments"]["tables"]["grid"] = {"model.n_layrs": [2]}
    with pytest.raises(SystemExit, match="n_layrs"):
        run_grid.expand(spec, "tables")
