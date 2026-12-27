# scripts/data/

Dataset plumbing: get the two pretraining datasets locally, mirror them to git/HF, measure their size. Dependency group: `uv sync --group scripts`.

| Script | Purpose | Typical entry point |
| --- | --- | --- |
| `fetch_datasets.py` | downloads keep-it-simple and keep-it-simple-multimodal into local folders | `make fetch-datasets` |
| `dataset_size.py` | byte-level token counts of both datasets | `python scripts/data/dataset_size.py` (writes `docs/experiments/results/dataset_size.json`) |
| `mirror_datasets_to_github.py` | re-shards both Hub datasets under GitHub's 100 MB cap onto a git branch | `make datasets-branch` / `make mirror-datasets` |
| `hf_copy.py` | one-off: mirrors external HF datasets (cosmopedia, bigbench, alpaca-cleaned, ToolACE, ultrafeedback) into the `ffurfaro/` account | manual run |

The dataset builders themselves live in [pretrain/](../pretrain/readme.md); loaders are `kairos.hf_data`.