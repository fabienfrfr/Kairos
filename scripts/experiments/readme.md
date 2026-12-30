# scripts/experiments/

Runners of every paper experiment and analysis: readiness checks, learning curves, the pilot study (section 5.7 / tables 14-15), the overfit suite, staged exploration and paper tables. Most have a `Makefile` target; resumable ones can be rerun after a time limit and pick up where they stopped.

## Readiness and data checks

| Script | Purpose | Typical entry point |
| --- | --- | --- |
| `check_pretraining_readiness.py` | trains tiny models on synthetic rows with the dataset schema (`data`, `train`, `bench`, `eval` subcommands) | `make readiness`, `make gpu-bench`, `make eval-checkpoint` |

## Learning curves and pilot (section 5.7)

| Script | Purpose | Typical entry point |
| --- | --- | --- |
| `learning_curves.py` | CE of the model on real rows, memorization set vs unseen rows per modality (`run`, `plot`) | `make sample-pretrain`-style runs; see docs/TRAINING.md |
| `pilot_plans.py` | writes the plan JSONs of the pilot runs next to their results | manual run |
| `pilot_floor.py` | unigram floors fitted on the 8 training rows and on 200 other rows | manual run; feeds `results/learning_curves/unigram_floor_large.json` |
| `pilot_analysis.py` | summarizes a batch of learning-curve JSONs: final CE vs floor, seed spread, tail slope | `python scripts/experiments/pilot_analysis.py results/learning_curves/learning_curves_real_seed*.json` |
| `pilot_curves.py` | pulls the curves of every run on the weights git branch into one JSON and plots them | manual run |

## Scale, memorization and exploration

| Script | Purpose | Typical entry point |
| --- | --- | --- |
| `modality_scale_grid.py` | equal-length grid over per-modality scale factors, scored by gain over the unigram floor (`run`, `table`, `plot`) | `make sample-pretrain`-style runs; see docs/TRAINING.md |
| `memorization_scaling.py` | one-example memorization with 1, 2, 4, 8 examples per modality (figure 4 bis) | manual run |
| `memorization_isolation.py` | the n=1 case: does a single row still memorize alone? (`run`, `table`) | manual run |
| `explore.py` | staged hyperparameter search with successive halving (`measure`, `run`; stages from `configs/explore.yaml`) | `make explore` (STAGE= for one stage) |

## Overfit suite

| Script | Purpose | Typical entry point |
| --- | --- | --- |
| `overfit_suite.py` | every overfit test in one command: text ablations, one example per modality, per scale factor | `make overfit` (PART= for a subset) |
| `overfit_report.py` | convergence speed of the one-example grids; source of the paper's speed table | `make overfit-report` |
| `run_stride_sweep.py` | single-scale stride sweep (planned_experiments.md item 1): patch size P via `model.stride`, §12 protocol, per modality and seed | manual run; results in docs/experiments/results/stride_sweep/ |

## Paper tables and figures

| Script | Purpose | Typical entry point |
| --- | --- | --- |
| `run_convergence_experiments.py` | reproduces the convergence experiments: tables, flow matching, held-out, curriculum | manual run; see configs/ablations/README.md |
| `run_training_algorithms.py` | reproduces the training-algorithm study: lr sweep, final runs, report tables | manual run; see configs/ablations/README.md |
| `make_heatmaps.py` | heatmap of the one-example grids, full example vs equal length | `make heatmaps` |
| `roofline.py` | roofline sizing of sparse-MoE training steps; source of the compute table | checked by tests/test_roofline.py and tests/test_paper.py |
| `paper_abstract.py` | plain-text arXiv abstract derived from the LaTeX one, so the two cannot drift apart | checked by tests/test_paper.py |
| `render_paper_figs.py` | renders every figure PDF of the paper into a sibling PNG for the French translation (needs poppler) | manual run; used by kairos_paper_fr.md |

## Shell launchers

| Script | Purpose | Typical entry point |
| --- | --- | --- |
| `run_lr_seeds.sh` | table 14: 30-step runs, 3 learning rates x 2 seeds; rerun to continue | manual run |
| `run_curve_seeds.sh` | figure 4 / table 15: 400-step curves, batch 4, lr 8e-3, seeds 0-2 | manual run |

The `exploration/` package next door holds the importable pieces these scripts use (example measures, planning, curve analysis).
- `plot_stride_heatmap.py`: CE heatmaps of the stride sweep (modality x patch size along training).


- `run_tab_sweeps.py`: the tab:sweeps variants. Every non-GPU experiment in one command: `python experiments.py` (repo root).
- `run_fix_ablation.py`: each model change removed in turn (article comparison).
