# Kairos weights

This branch holds **training checkpoints only** — no Python code (it is an orphan branch, unrelated history from `dev`).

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

One folder per run name (`--name real_full` → `checkpoints/kairos-multimodal/real_full/`).

## Current contents

- `real_01`: classic curriculum run (MAE → transition → diffusion). No `last.pt` was kept, so it cannot be resumed —
  use `checkpoints/best.pt` as a starting point instead.

## Using these weights on another machine

1. Clone this branch only: `git clone --branch models --single-branch https://github.com/fabienfrfr/Kairos.git kairos-weights`
2. Copy the run folder into your working copy's `checkpoints/` directory (the same path the training writes to).
3. Train with the matching code from `dev`, pointing at the restored `--name`; it resumes from `last.pt` if present.

Compatibility caveat: checkpoints carry a state dict tied to the model architecture of their commit — after an
architecture change (e.g. the memory-gate rewrite), older runs are not reloadable and need a fresh start.

## Updating this branch

Sync is manual for now: copy new run folders here, commit, `git push`. An automated `scripts/sync_models.py`
is planned but not yet implemented.