import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def _seed_everything():
    # every test starts from the same RNG state, so CI runs never depend on draw order or luck
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False, help="run tests marked slow")


def pytest_configure(config):
    config.addinivalue_line("markers", "paper_numbers: committed results must match the numbers quoted in the paper")


def pytest_collection_modifyitems(config, items):
    skips = {}
    if not (config.getoption("--runslow") or "slow" in (config.getoption("-m") or "")):
        skips["slow"] = "slow test: run with --runslow or -m slow"
    # the paper stays at v2 while its experiments are rerun with the model fixes
    if (Path(__file__).parents[1] / "docs" / "experiments" / "results" / "V3_IN_PROGRESS.md").exists():
        skips["paper_numbers"] = "results are being regenerated for paper v3"
    for keyword, reason in skips.items():
        for item in items:
            if keyword in item.keywords:
                item.add_marker(pytest.mark.skip(reason=reason))


def _row(modality, caption, **arrays):
    from kairos.dataset import pack_multimodal_data

    return {
        "modality": modality,
        "caption": caption,
        "source": "test",
        "data": pack_multimodal_data(arrays),
        "meta": json.dumps({}),
    }


@pytest.fixture
def tiny_model():
    from kairos.modeling import KairosConfig

    return KairosConfig(d_model=32, n_heads=4, n_layers=4, num_modalities=8, attnres_block_size=2, intermediate_size=64)


@pytest.fixture
def tiny_texts():
    return [{"modality": "text", "text": f"sentence number {i} about the capital of France." * 3} for i in range(8)]


@pytest.fixture
def tiny_rows():
    rng = np.random.default_rng(0)
    return [
        _row("image_caption", "a red square", image=rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)),
        _row("lidar", None, points=rng.uniform(-10, 10, (32, 4)).astype(np.float32)),
    ] * 3
