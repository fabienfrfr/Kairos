# Datasets

The two pretraining datasets, how they are built, mirrored and loaded. Sizes, run scope and training commands: [TRAINING.md](TRAINING.md); ablation logs and readiness audits: [experiments/README.md](experiments/README.md).

## The two datasets

| Dataset | What it is | Source of truth |
| --- | --- | --- |
| `ffurfaro/keep-it-simple` | text (bidirectional prompt/text symmetry pairs) | builders in [`scripts/pretrain/`](../scripts/pretrain/readme.md) |
| `ffurfaro/keep-it-simple-multimodal` | text + image, audio, video, lidar, control streams | builder in [`scripts/pretrain/build_keep_it_simple_multimodal.py`](../scripts/pretrain/build_keep_it_simple_multimodal.py) |

Byte-level token counts and the token share of each source: `docs/experiments/results/dataset_size.json`
(`python scripts/data/dataset_size.py`); the scope tables are in [TRAINING.md](TRAINING.md#scope-what-each-run-covers-and-why-the-small-runs-exist).

## Build (once, resumable)

```bash
make build-multimodal   # pushes to ffurfaro/keep-it-simple-multimodal; rerun after a time limit
```

Two sources are gated on the Hub ([finevideo](https://huggingface.co/datasets/HuggingFaceFV/finevideo),
[Cosmos-Transfer-LidarGen](https://huggingface.co/datasets/nvidia/Cosmos-Transfer-LidarGen-Example)): accept their terms,
then `huggingface-cli login` or export `HF_TOKEN`.

## Mirror without Hugging Face access

```bash
make datasets-branch    # re-shards both datasets onto the git branch "datasets" (100 MB cap per file)
```

Import them back with `hf_data.github: <user>/<repo>@datasets` (see `configs/pretrain_sample_github.yaml`) or
`kairos.hf_data.load_github_datasets("<user>/<repo>@datasets")`; the branch is cached in `~/.cache/kairos/datasets`.
Full walkthrough: [experiments/share_datasets.md](experiments/share_datasets.md).

The builders can also write to a local folder (`make fetch-datasets` downloads instead) for fully offline runs;
what works without the Hub and what does not is audited in
[experiments/pretraining_readiness.md](experiments/pretraining_readiness.md).

## Training with them

- `make train` — pilot on 1 % of the text (`configs/pretrain_real.yaml`).
- `make sample-pretrain` — small run with the settings that converged fastest (lr 8e-3, per-modality scale factors); after `make fetch-datasets`.
- `make notebook` — marimo walkthrough using both datasets, logs to TensorBoard.
- `python train.py --push USER/REPO` — trains and publishes everything (`pipe.push_to_hub("ffurfaro/kairos")`, native HF format).

## Mirror other HF datasets (one-off)

[`scripts/data/hf_copy.py`](../scripts/data/hf_copy.py) copies cosmopedia, bigbench, alpaca-cleaned, ToolACE and
ultrafeedback into the `ffurfaro/` account; edit its dataset list before running.