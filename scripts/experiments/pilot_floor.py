"""Unigram floors of the section 5.7 curves: fitted on the 8 training rows (as in table 15) and on 200 other rows.

Usage: python scripts/experiments/pilot_floor.py [--rows-pkl /tmp/curves/seed0/rows.pkl]  ->  docs/experiments/results/learning_curves/unigram_floor_large.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import check_pretraining_readiness as rd
import modality_scale_grid as grid
import yaml
from exploration.measures import unigram_floor

OUT = ROOT / "docs" / "experiments" / "results" / "learning_curves" / "unigram_floor_large.json"
TOP, LARGE = 16, 200


def floors(train: list, held: list, other: list, factors: dict, tokenizer) -> dict[str, dict[str, float]]:
    """Per modality: floors fitted on the training rows and on `other`, scored on the unseen rows."""
    from exploration.modalities import KEY

    def ids(rows: list, modality: str) -> list[int]:
        return grid.modality_ids(rows, modality, factors.get(modality), tokenizer)

    out = {}
    for modality in sorted({r["modality"] for r in train}):
        size = len(tokenizer)
        test = ids([r for r in held if r["modality"] == modality], modality)
        small = unigram_floor(ids([r for r in train if r["modality"] == modality], modality), test, size)
        large = unigram_floor(ids(other[modality], modality), test, size)
        out[KEY[modality]] = {"small": small, "large": large, "large_rows": len(other[modality])}
    return out


def main() -> None:
    from kairos.hf_data import load_hf_examples
    from kairos.tokenizer import KairosTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows-pkl", default="/tmp/curves/seed0/rows.pkl")
    opts = parser.parse_args()
    train, held = pickle.loads(Path(opts.rows_pkl).read_bytes())
    spec = yaml.safe_load((ROOT / "configs" / "pretrain_real.yaml").read_text())["hf_data"]
    groups = rd.group_by_modality(load_hf_examples(spec)[0])
    other = {m: rows[TOP : TOP + LARGE] for m, rows in groups.items()}
    result = floors(train, held, other, rd.REAL_SCALE_FACTORS, KairosTokenizer())
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
