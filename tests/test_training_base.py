import argparse
import json
import re
from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).parents[1]


def _config():
    return yaml.safe_load((_ROOT / "configs" / "pretrain_real.yaml").read_text())


def test_real_config_builds_and_keeps_the_pretraining_architecture():
    from kairos.cli import _model_kwargs
    from kairos.modeling import KairosConfig
    from kairos.pipeline import DataConfig, TrainConfig

    cfg, base = _config(), yaml.safe_load((_ROOT / "configs" / "pretrain.yaml").read_text())
    assert cfg["model"] == base["model"]
    KairosConfig(**_model_kwargs(cfg["model"]))
    data, train = DataConfig(**cfg["data"]), TrainConfig(**cfg["train"])
    assert data.max_len == 1024 and data.batch_size == 16
    assert train.lr == pytest.approx(0.008) and train.hub_repo_id is None and train.warmup_frac == pytest.approx(0.05)
    assert (train.mae_epochs, train.transition_epochs, train.diffusion_epochs) == (1, 1, 2)


def test_real_config_data_settings_match_the_scripts_and_use_percentages():
    import importlib.util
    import sys

    sys.path.insert(0, str(_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "readiness", _ROOT / "scripts" / "experiments" / "check_pretraining_readiness.py"
    )
    readiness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(readiness)
    cfg = _config()
    assert cfg["data"]["modality_scale_factors"] == readiness.REAL_SCALE_FACTORS
    hf = cfg["hf_data"]
    assert hf["github"].endswith("@datasets") and hf["text_shuffle"] is True
    assert 0.1 <= hf["eval_pct"] <= 100 and 0 < hf["text_pct"] <= 100  # percentages, not fractions


def test_documented_make_targets_exist_and_paths_match_the_run_directory():
    makefile = (_ROOT / "Makefile").read_text()
    doc = (_ROOT / "docs" / "TRAINING.md").read_text()
    for target in ("train", "eval-checkpoint", "gpu-bench", "datasets-branch", "sample-pretrain"):
        assert re.search(rf"^{target}:", makefile, re.MULTILINE), target
        assert f"make {target}" in doc or target in doc
    assert "kairos pretrain configs/pretrain_real.yaml --no-push" in makefile
    assert "checkpoints/kairos-multimodal/pilot-mae-transition-diffusion/checkpoints/best.pt" in makefile + doc
    assert _config()["train"]["run_dir"] == "checkpoints/kairos-multimodal/pilot-mae-transition-diffusion"


@pytest.mark.integration
def test_eval_command_reads_a_saved_checkpoint(tmp_path):
    import importlib.util
    import sys

    sys.path.insert(0, str(_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "readiness2", _ROOT / "scripts" / "experiments" / "check_pretraining_readiness.py"
    )
    readiness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(readiness)
    args = argparse.Namespace(
        source="synthetic",
        per_modality=2,
        batch_size=2,
        lr=0.008,
        no_compile=True,
        scale_factors=json.dumps(readiness.DEFAULT_SCALE_FACTORS),
        run_dir=str(tmp_path / "run"),
        max_per_modality=5,
        spec=None,
        text_repo=None,
        multimodal_repo=None,
        config=None,
        checkpoint=None,
        eval_batches=2,
    )
    pipe = readiness.build_pipeline_from_config(
        *readiness.load_rows(args), 2, readiness.DEFAULT_SCALE_FACTORS, args.run_dir, 0.008, False
    )
    pipe.build()
    ckpt = tmp_path / "model.pt"
    pipe._save(ckpt, 1.0, 1)
    args.checkpoint = str(ckpt)
    out = readiness.run_eval(args)
    assert set(out["ce"]) == {"train", "heldout"} and out["ce"]["train"]["all"] > 0
    assert {"TEXT", "IMAGE"} <= set(out["ce"]["train"]["by_modality"])


def test_full_config_is_one_epoch_over_everything_without_curriculum():
    from kairos.pipeline import DataConfig, TrainConfig

    cfg = yaml.safe_load((_ROOT / "configs" / "pretrain_full.yaml").read_text())
    real = _config()
    assert (
        cfg["hf_data"]["text_pct"] == 100
        and cfg["hf_data"]["multimodal_repeat"] == 1
        and cfg["hf_data"]["github"] == real["hf_data"]["github"]
    )
    train = TrainConfig(**cfg["train"])
    assert (train.mae_epochs, train.transition_epochs, train.diffusion_epochs, train.epochs) == (0, 0, 1, 1)
    assert (
        cfg["model"] == real["model"]
        and cfg["data"]["modality_scale_factors"] == real["data"]["modality_scale_factors"]
    )
    assert DataConfig(**cfg["data"]).batch_size == 32 and train.hub_repo_id is None
    assert "train-full:" in (_ROOT / "Makefile").read_text()


def test_dataset_size_file_matches_the_paper_and_the_training_doc():
    size = json.loads((_ROOT / "docs" / "experiments" / "results" / "dataset_size.json").read_text())
    tex = (_ROOT / "docs" / "paper" / "kairos_paper.tex").read_text(encoding="utf-8")
    doc = (_ROOT / "docs" / "TRAINING.md").read_text()
    braces = lambda n: f"{n:,}".replace(",", "{,}")
    for value in (size["text"]["rows"], size["multimodal"]["rows"], size["windows_of_1024"]):
        assert braces(value) in tex and f"{value:,}" in doc, value
    assert size["total_tokens"] == size["text"]["bytes"] + size["multimodal"]["tokens"]
    assert f"{size['multimodal']['tokens'] / size['total_tokens'] * 100:.1f}\\%" in tex
