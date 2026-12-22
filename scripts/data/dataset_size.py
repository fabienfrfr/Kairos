"""Size of the two pretraining datasets in tokens (byte-level), from the GitHub branch cache or local folders.

Text: bytes of `prompt` + `text` per source (about one token per byte). Multimodal: tokens per modality with the real-data scale
factors of check_pretraining_readiness.py. Writes docs/experiments/results/dataset_size.json.

Usage: python scripts/data/dataset_size.py [--github owner/repo@branch] [--out PATH]
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))


def text_size(folder: str) -> dict:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    per: dict[str, list[int]] = {}
    rows = 0
    for path in sorted(glob.glob(f"{folder}/*.parquet")):
        table = pq.read_table(path, columns=["prompt", "text", "seed_data"])
        rows += table.num_rows
        for source in pc.unique(table["seed_data"]).to_pylist():
            sub = table.filter(pc.equal(table["seed_data"], source))
            size = pc.sum(pc.binary_length(sub["text"])).as_py() + pc.sum(pc.binary_length(sub["prompt"])).as_py()
            entry = per.setdefault(source, [0, 0])
            entry[0] += sub.num_rows
            entry[1] += size
    return {
        "rows": rows,
        "bytes": sum(b for _, b in per.values()),
        "by_source": {k: {"rows": n, "bytes": b} for k, (n, b) in per.items()},
    }


def multimodal_size(folder: str) -> dict:
    import check_pretraining_readiness as rd
    from datasets import load_dataset

    rows = list(load_dataset(folder, split="train"))
    stats = rd.token_stats(rd.group_by_modality(rows), 1024, 3, rd.REAL_SCALE_FACTORS)
    return {
        "rows": len(rows),
        "tokens": sum(v["tokens_total"] for v in stats.values()),
        "by_modality": {k: {"rows": v["examples"], "tokens": v["tokens_total"]} for k, v in stats.items()},
        "scale_factors": rd.REAL_SCALE_FACTORS,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--github", default="fabienfrfr/Kairos@datasets")
    parser.add_argument("--out", default=str(ROOT / "docs" / "experiments" / "results" / "dataset_size.json"))
    args = parser.parse_args()
    from kairos.hf_data import fetch_github

    dirs = fetch_github(args.github)
    result = {"text": text_size(str(dirs["text_repo"])), "multimodal": multimodal_size(str(dirs["multimodal_repo"]))}
    total = result["text"]["bytes"] + result["multimodal"]["tokens"]
    result["total_tokens"] = total
    result["windows_of_1024"] = round(total / 1024)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(
        f"text {result['text']['bytes']:,} bytes, multimodal {result['multimodal']['tokens']:,} tokens, {result['windows_of_1024']:,} windows"
    )


if __name__ == "__main__":
    main()
