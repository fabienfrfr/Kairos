import json
import random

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


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow") or "slow" in (config.getoption("-m") or ""):
        return
    skip_slow = pytest.mark.skip(reason="slow test: run with --runslow or -m slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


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
