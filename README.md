# Kairos weights

This branch holds **training checkpoints only** — no Python code (it is an orphan branch, unrelated history from `dev`).

## Repository layout: three branches, three assets

- `dev` / `main`: the Python code.
- `models` (this branch): training checkpoints, pushed here after runs so weights survive anywhere and can be fetched on another machine without cloning the code.
- `datasets`: parquet mirrors of the Hugging Face datasets (`keep-it-simple`, `keep-it-simple-multimodal`), which the training loads offline via `kairos/hf_data.py`.

A run therefore needs **both** the code (from `dev`) and its checkpoint folder (from `models`, copied back into `checkpoints/`).

## Layout

```text
checkpoints/<model-family>/<run>/
  checkpoints/best.pt        best validation loss seen so far
  checkpoints/step_*.pt      periodic snapshots
  metrics.jsonl              per-step losses / eval metrics
  training_config.json       exact config the run was launched with
  launch.json                batch size and environment picked at launch (resume needs the same batch size)
  tensorboard/               event files
```

One folder per run name (`--name pilot-diffusion` → `checkpoints/kairos-multimodal/pilot-diffusion/`). Without `--name`, the
name is derived from the arguments: `<scope>-<stages>` — `pilot` below 10 % of the text, `full` otherwise, then the active
curriculum stages (see `docs/TRAINING.md` on branch `dev`).

## Current contents

- `pilot-mae-transition-diffusion` (renamed from `real_01`): the classic curriculum pilot on 1 % of the text (MAE → transition → diffusion).
  No `last.pt` was kept, so it cannot be resumed — use `checkpoints/best.pt` as a starting point instead.

## Using these weights on another machine

1. Clone this branch only: `git clone --branch models --single-branch https://github.com/fabienfrfr/Kairos.git kairos-weights`
2. Copy the run folder into your working copy's `checkpoints/` directory (the same path the training writes to).
3. Train with the matching code from `dev`, pointing at the restored `--name`; it resumes from `last.pt` if present.

Compatibility caveat: checkpoints carry a state dict tied to the model architecture of their commit — after an
architecture change (e.g. the memory-gate rewrite), older runs are not reloadable and need a fresh start.

## Updating these branches

- **Weights (`models`)**: manual for now — copy new run folders into `checkpoints/`, commit, `git push`. An automated
  `scripts/sync_models.py` is planned but not yet implemented.
- **Data (`datasets`)**: automatic — the dataset build script ends with the mirror step: after pushing to Hugging Face,
  `scripts/mirror_datasets_to_github.py` re-shards both datasets under GitHub's 100 MB limit and pushes them to
  `origin/datasets`. To run it manually:
  `python scripts/mirror_datasets_to_github.py --out .datasets-branch --push --branch datasets`