# Experiments: how to reproduce them

Reproducible logs and raw results behind the paper (`docs/paper/`). Each experiment has a script, a raw-results
file and an interpretation log. Scripts are resumable: they skip finished runs, so a command that hits the time limit
is simply run again until it prints `<name> complete`.

## Environment (the one used for every reported number)

- CPU only, one core (`nproc` = 1), Python 3.12.3, torch 2.15.0 (CPU), transformers 5.23.0 (suite also passes with
  5.26.0; releases >= 5.25 needed two fixes made in this repo: a test spy as `nn.Module`, and `kairos/_compat.py`
  skipping a CUDA probe that segfaults on CPU-only machines).
- Install torch with `bash scripts/setup/setup_limited_sandbox_torch.sh && source ~/torch_env.sh` (never GPU wheels,
  never with its dependencies). `torch.optim.Muon` is needed for the Muon arm.
- Run with `HF_HUB_OFFLINE=1` (the scripts set it); commands are limited to 300 s there: use `--budget-s` and rerun.

## Determinism

`kairos overfit --seed N` seeds initialization, step order and masking; a repeated run matched bit for bit on this
machine (before and after the optimizer refactor). Bit-exactness is not claimed across other hardware or torch
versions. The original tables of `ablations_codec_attention.md` (§1-§10) predate this fix and are **not reproducible**;
§12 replaces §1 and the 600-step row of §7.

## Experiments

| Experiment | Command | Runs | Raw results | Paper section | Log |
|---|---|---:|---|---|---|
| Codec and attention tables (600 steps, `p_max=0.3`) | `python scripts/experiments/run_convergence_experiments.py tables` | 26 | `results/tables.json`, `results/curves/` | Results, Table 3 | `ablations_codec_attention.md` §12 |
| Training objective: weight and path (1800 steps) | `... flow` | 12 | `results/flow.json` | Results, objective | §11a |
| Same on unseen passages (1000 steps) | `... heldout` | 12 | `results/heldout.json` | Results, objective | §11b |
| Curriculum vs none (1800 steps) | `... curriculum` | 4 | `results/curriculum.json` | Results, curriculum | §13 |
| Same three at the tuned rate 8e-3 | `... flow/heldout/curriculum --lr 0.008` | 28 | `results/*_lr0.008.json` | Results, objective and curriculum | §11c, §13 |
| Pretraining readiness on dataset-schema rows (4 lr) | `python scripts/experiments/check_pretraining_readiness.py train --per-modality 14 --lr 0.008` | 4 | `results/pretraining/pretraining_readiness_lr*.json` | not in the paper | `pretraining_readiness.md` |
| Training start on real rows (2 lr) | `... check_pretraining_readiness.py train --source hf --max-per-modality 10 --batch-size 4 --lr 0.008` | 2 | `results/pretraining/pretraining_real_*.json` | Results, readiness | `pretraining_readiness.md` |
| Per-modality learning curves on real rows (400 steps) | `python scripts/experiments/learning_curves.py run --steps 400 --rows 8 --eval-every 25` | 2 | `results/learning_curves/learning_curves_real*.json` | Results, readiness (Figure) | `pretraining_readiness.md` |
| Scale factors by modality, each alone (9 runs, 50 steps) | `python scripts/experiments/modality_scale_grid.py run` | 9 | `results/scale_grid*/` | Results, readiness | `docs/TRAINING.md` |
| Optimizer and noise sampling | `python scripts/experiments/run_training_algorithms.py sweep`, then `final` | 62 | `results/training_algorithms.jsonl` | Results, training algorithm | `training_algorithms.md` |

(`...` is `python scripts/experiments/run_convergence_experiments.py`; `python ... report` prints the tables.
To start over, delete the matching `results/*.json`.) Configs live in `configs/ablations/`; the exact flags of each
run are built by `command()` in the scripts. Datasets: `rtx_quickstart.md` (GPU) and `share_datasets.md` (GitHub mirror
for the analysis sandbox).

## Checks tying the paper to the data

`tests/test_convergence_experiments_script.py` recomputes the quoted means and standard deviations from the committed
raw results and checks that they appear in the paper; `tests/test_training_algorithms_script.py` tests the sweep
selection rule and the report. Run `pytest -m "not integration" tests/`.

## Known limits of the measurements

- Sampling accuracy printed by `overfit` is measured on one batch drawn from the training subset, so it depends on the
  random state consumed by the arm (values cluster at 1.0, 0.75 and 0.51). Compare samplers within a run, not across arms.
- Not rerun with seeds: the single-run sweeps of `ablations_codec_attention.md` §2-§6 and the checks of §7.
- Runs without `--lr` use 1e-3, which was never swept; the same experiments were repeated at the swept rate (separate
  result files) and the `train_*` arms use it too.
- Everything is a memorization or tiny-scale test: one sentence or 96 short passages, 2-8 M parameters.

## Staged exploration

`make explore [STAGE=scale]` runs the stages of `configs/explore.yaml` (noise, scale and codec, optim, mixture,
capacity) with seeds, successive halving and a confirmation against current values; results in `results/explore/`. The
first stage checks that each modality can memorise one example at the current factor and at factor 1.

`make overfit [PART=...]` runs the text ablations above plus one-example grids per modality (`PART=multimodal`) or per
scale factor and codec (`PART=scale`, plan `configs/overfit.yaml`); `PART=scale_equal` repeats the grid with every
factor cropped to the same number of tokens, removing the length confound of the plain part. Results in
`results/overfit/`.

`make heatmaps` redraws `docs/paper/fig_overfit_heatmap.pdf`; `make overfit-report` regenerates
`docs/paper/tables/overfit_speed.tex` and the convergence JSON from the saved curves.
`scripts/experiments/paper_abstract.py` writes `docs/paper/arxiv_abstract.md`; `tests/test_paper.py` fails if it drifts.