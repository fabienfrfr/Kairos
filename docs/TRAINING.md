# Training base

The model of `configs/pretrain.yaml` (d_model 64, 4 layers, 7 routed experts, about 3.8 M parameters) trained on the two datasets
(`ffurfaro/keep-it-simple` text, `ffurfaro/keep-it-simple-multimodal`), read from the GitHub branch `datasets` so that no Hugging Face
access is needed. Everything is driven by one yaml and one command.

## Setup (once)

```bash
uv sync --extra fast-attn --group dev          # NVIDIA GPU, Linux or WSL2 (see docs/experiments/rtx_quickstart.md)
make datasets-branch                           # only if the branch does not exist yet (needs Hugging Face access and push rights)
```

The branch is downloaded on first use into `~/.cache/kairos/datasets` (the repository must be public; edit `hf_data.github` in
the config to use another `owner/repo@branch`). To train from the Hub or from local folders instead, replace `github:` by
`text_repo:` / `multimodal_repo:`.

## Commands

| Goal | Command |
|---|---|
| Does the code run? (4 sentences, CPU, about a minute) | `kairos pretrain minimal --no-push` |
| Check the data and the context fit | `python scripts/experiments/check_pretraining_readiness.py data --source hf --spec configs/pretrain_real.yaml` |
| Measure the GPU: seconds per step, tokens/s, memory per batch size | `make gpu-bench` |
| Small sample run (batch 4, lr 8e-3) | `make sample-pretrain` or `kairos pretrain configs/pretrain_sample_github.yaml --no-push --name sample` |
| **Pilot / real training on 1% of the text** | `make train` (= `kairos pretrain configs/pretrain_real.yaml --no-push`) |
| **One epoch over 100% of both datasets** | `make train-full` (= `kairos pretrain configs/pretrain_full.yaml --no-push`; read "Scope") |
| Same with overrides | `make train NAME=real_02 ARGS="--set data.batch_size=32 --set train.lr=0.003 --set hf_data.text_pct=5"` |
| Resume | rerun the same command (picks up `last.pt` of the run) |
| Start over | add `--force-restart` to `ARGS` |
| Plain CE per modality of a checkpoint | `make eval-checkpoint CKPT=checkpoints/kairos-multimodal/pilot-mae-transition-diffusion/checkpoints/best.pt` |
| Curves | `tensorboard --logdir checkpoints` |
| Curves of every run on the weights branch | `python scripts/experiments/pilot_curves.py` (writes `docs/experiments/results/pilot_curves.json` + three comparison figures in `docs/paper/`, reads `origin/models`) |
| Per-modality learning curves on a small real subset (memorization set vs unseen rows) | `python scripts/experiments/learning_curves.py run --steps 400 --rows 8 --eval-every 25 --work /tmp/learning_curves` (about 40 min on one CPU core; rerun the same command after a time limit to resume) |
| Plot them | `bash scripts/experiments/run_curve_seeds.sh` (seeds 0-2, rerun until "all seeds done"), then `learning_curves.plot_seeds` |
| Short start, 3 rates x 2 seeds | `bash scripts/experiments/run_lr_seeds.sh` |
| Weights of a finished run | `checkpoints/kairos-multimodal/<name>/checkpoints/best.pt` |

`ARGS` accepts any `kairos pretrain` option; `--set section.key=value` overrides a config value (JSON values accepted). Outputs go to
`checkpoints/kairos-multimodal/<name>/` (`checkpoints/last.pt`, rewritten at every training step and never removed — always the latest state, so any crash is resumable from step 1 onward and a clean finish still leaves the final weights in `last.pt`; `checkpoints/best.pt` on best held-out plain CE **within the diffusion stage only** (MAE/transition losses are not comparable candidates; runs without a diffusion stage select ungated); `step_*.pt` periodic checkpoints on the `save_every` modulo; `tensorboard/`; `training_config.json`).

When `--name` is omitted, the run name is derived from the arguments: `<scope>-<stages>` — `pilot` when `hf_data.text_pct` < 10 %
(a scale test), `full` otherwise, followed by the active curriculum stages (`full-diffusion`, `pilot-mae-transition-diffusion`, …).
Rerunning it resumes that folder. If the name's folder already exists **and** a hyperparameter you set differs from the stored
`training_config.json`, a compact suffix forks off a new folder (`pilot-diffusion-lr0.003`) instead of resuming; when more than two
keys differ, `-x<n>` counts them. `--name` always overrides all of this.

## What the config sets (`configs/pretrain_real.yaml`)

| Setting | Value | Why |
|---|---|---|
| `hf_data.text_pct`, `text_shuffle` | 1, true | a random 1% of the text (about 6 400 rows) next to all 6 336 multimodal rows; about 13 000 windows |
| `hf_data.eval_pct` | 1.0 | a percentage: about 127 held-out rows (the library default 0.001 gives a single example) |
| `data.max_len`, `stride`, `pack` | 1024, 3, true | as `pretrain.yaml` |
| `data.modality_scale_factors` | image 2, video 4, lidar 4, audio 16, control 8 | one example fits one window (`pretraining_readiness.md`) |
| `data.batch_size` | 16 | raise to what `make gpu-bench` allows |
| `train.lr` | 8e-3 | best of 3e-3 / 8e-3 on the real-data start; 3e-4 (the old default) was the slowest on synthetic rows |
| `train.warmup_frac` | 0.05 | precaution for a high rate; not tested at this scale |
| `mae_epochs`, `transition_epochs`, `diffusion_epochs` | 1, 1, 2 | the curriculum; an epoch is one pass over the windows |
| `eval_every`, `save_every` | 100, 400 steps | evaluation, periodic `step_*.pt`; `last.pt` is written at every step and kept even after a clean finish; `best.pt` is rewritten only while the diffusion stage runs (held-out plain CE must improve — MAE-phase values never take the slot); falls back to raw epoch-average loss only if no evaluation ever produced a plain CE |
| `hub_repo_id` | null | no push; set it (and drop `--no-push`) to publish |

## Training modes: every curriculum variant

The "curriculum" is one schedule, not three runs: `trainer.stage_mask_schedule` maps the global step to the active `(mask_p_max,
mask_reweight)` pair as a pure function of the persisted step — resuming never loses or reorders a stage. Stage lengths are counted
in epochs; an epoch is one pass over all windows (`steps_per_epoch = ceil(windows / batch_size)`, divided by the GPU count under DDP).
Any combination below is valid as long as `mae_epochs + transition_epochs + diffusion_epochs > 0` (enforced at launch).

| Mode | Exact settings | What the schedule does |
|---|---|---|
| **Diffusion from start** (pure masked diffusion, no curriculum) | `--set train.mae_epochs=0 --set train.transition_epochs=0` (keeps the config's total epochs: **4** on `pretrain_real.yaml`, comparable with the full curriculum) — add `--set train.diffusion_epochs=N` or the deprecated shortcut `--set train.epochs=N` to set another length | From step 0, flat at the targets (`mask_p_max`, `mask_reweight`). This is what `configs/pretrain_full.yaml` runs ("1 epoch, no curriculum"). |
| **MAE only** (fixed-rate corruption, never reaches diffusion) | `--set train.mae_epochs=N --set train.transition_epochs=0 --set train.diffusion_epochs=0` | The whole run stays at `(mask_mae_p_max, mask_reweight=False)` — cheap and stable by design. |
| **MAE → diffusion, no ramp** (hard switch after the MAE phase) | `--set train.mae_epochs=N --set train.transition_epochs=0 --set train.diffusion_epochs=M` | `transition_steps = 0` makes the schedule jump straight from the MAE values to the targets at step `mae_steps`; covered by `test_train_zero_transition_epochs_jumps_straight_from_mae_to_diffusion`. |
| **Transition → diffusion** (ramp without an MAE phase) | `--set train.mae_epochs=0 --set train.transition_epochs=N --set train.diffusion_epochs=M` | No flat MAE phase; the ramp still starts from `mask_mae_p_max` and climbs to the targets over N epochs. |
| **MAE → transition only** (no diffusion stage) | `--set train.mae_epochs=N --set train.transition_epochs=M --set train.diffusion_epochs=0` | Ends on the target values right after the ramp; useful for short pilots of one regime change. |
| **Full curriculum** (default of `configs/pretrain_real.yaml`) | `mae_epochs: 1, transition_epochs: 1, diffusion_epochs: 2` | MAE at `(0.3, off)` → linear ramp → flat diffusion at `(1.0, on)`. |

Example — comparable 4-epoch pure diffusion over the same data as `make train` (default length, same steps and eval points
as the curriculum), with a custom lr:

```bash
python train.py --name diff_from_start \
  --set train.mae_epochs=0 --set train.transition_epochs=0 --set train.lr=0.004
```

To shorten or lengthen it explicitly, add `--set train.diffusion_epochs=N` (e.g. `=1` for a 1-epoch probe).

`make train NAME=... ARGS="--set ..."` is a thin wrapper that runs the same `kairos pretrain` command; the two forms are equivalent,
so every `--set` below works identically from `python train.py`.

Notes:

- Never mix `epochs` with the three stage keys in one launch: `epochs` is applied after them and overwrites whatever they hold.
- The loss definition changes at every regime change (plain CE at `(p, reweight off)`, `1/p`-weighted CE at diffusion targets), so it is
  not comparable across stages — see "Reading the run" below.
- The knobs of each regime live in `TrainConfig`: `mask_mae_p_max` / `mask_reweight` (stage 1), `mask_p_max` / `mask_reweight`
  (diffusion targets; `mask_reweight` is also accepted as a float in [0, 1], which interpolates the weighting smoothly instead of
  switching it), `mask_path: linear|cubic` (the flow path of p; cubic = noised proportion grows as t³), `noise_kind: uniform|mask`
  (random byte vs `<MASK>` token), `mask_sampling: uniform|stratified|antithetic`.

## Reading the run

- The loss in the logs changes definition by stage (plain CE in the MAE stage, a `1/p`-weighted CE in the diffusion stage), so its
  value is not comparable across stages. Use `make eval-checkpoint` for a stage-independent number: plain CE per modality on the
  same seeded masks (the starting value is `ln 290` = 5.67).
- On a 30-step start, text, lidar and audio learned (held-out CE 5.69 -> 3.80, 5.67 -> 3.30, 5.68 -> 4.82 at lr 8e-3). Image and
  video ended above 5.67 on the held-out rows (5.82 and 6.00) and control above it on the training windows (6.18). The first thing to
  watch in a long run is whether those three go below 5.67 on held-out rows.
- `skipped non-finite batches` should stay at 0; a nonzero count means the rate is too high (the run aborts after
  `max_consecutive_nan`).
- Not established: how long the run must be, the throughput on a GPU, and whether `lr = 8e-3` stays stable over thousands of steps
  (it was only tried for 30 steps on real rows, and 51 steps on synthetic rows).

## Verified in the CPU sandbox (not on a GPU)

- `kairos pretrain configs/pretrain_real.yaml --no-push --name smoke_real --set data.batch_size=4`: downloads the branch into the cache
  (535 MB), builds the data and trains; 14 008 optimizer steps in total at batch 4 (4 epochs of 3 502, so 3 502 steps in all at batch 16),
  3.6 to 5.8 s per step on one CPU core (about 14 to 23 hours for the whole run at batch 4: it needs the GPU), `eval` lines every 10 steps with the
  evaluation loss going 8.20 -> 6.55 over the first 40 steps.
- Rerunning the same command prints `found last.pt ... resuming` and continues from step 41.
- `make eval-checkpoint` on that checkpoint after about 60 steps gave a plain CE of 5.08 on training windows (text 4.11, image 5.58,
  video 5.59, audio 5.69, lidar 5.24, control 5.99; the held-out sample of this small check has only text and image rows).

## Scope: what each run covers, and why the small runs exist

**The datasets in full** (`python scripts/data/dataset_size.py`, `docs/experiments/results/dataset_size.json`; byte-level, about one token per byte):

| | rows | tokens | share of tokens |
|---|---:|---:|---:|
| text (`keep-it-simple`) | 640,646 | 898,413,041 | 99.4% |
| multimodal (`keep-it-simple-multimodal`, real scale factors) | 6,336 | 5,509,252 | 0.6% |
| total | 646,982 | 903,922,293 | about 882,737 windows of 1024 |

Text by source (bytes): cosmopedia 58.7% (100,000 rows of about 5 KB), simple-english 35.4%, opus_books en-fr 3.4%, vikidia-fr 2.6%.
Multimodal tokens: image 79%, control 13.5%, audio 2.8%, lidar 2.4%, video 2.2%.

| Run | Text used | Multimodal used | Passes | Where |
|---|---|---|---|---|
| `pretrain_full.yaml` (`make train-full`) | 100% | 100% | 1 epoch, no curriculum | GPU, to do |
| `pretrain_real.yaml` (`make train`) | random 1% (about 6 400 rows) | 100% | 4 epochs (curriculum 1/1/2) | GPU, to do |
| 400-step learning curves (paper figure) | 8 rows (0.0012% of the rows) | 8 rows per modality (image 0.18%, audio 3.0%, video 3.2%, lidar 3.7%, control 0.73%) | about 47 passes over 34 windows | **CPU** |
| 30-step start (paper table) | 10 rows | 10 rows per modality (image 0.22%, audio 3.7%, video 4.0%, lidar 4.6%, control 0.91%) | 40 windows, 30 steps | **CPU** |

Every run I made was on one CPU core, none on a GPU. Tokens seen: the 30-step start saw 122,880 tokens, 0.014% of one epoch over everything; the 400-step run saw 1,638,400 tokens, 0.18% of one epoch.
One epoch over 100% is about 882,737 windows: 55,163 steps at batch 16, 27,582 at batch 32, 13,791 at batch 64. On this CPU a step of batch 4 takes about 4.1 s (about 1 000 tokens per second),
which would be about 10 days for one epoch; the GPU throughput is what `make gpu-bench` measures, and the duration is `903,922,293 / tokens per second`.

**Why the small runs were made.** They are a pilot before an expensive run, to decide whether to continue. They check that the pipeline trains on every modality without
non-finite batches, how many context windows one example needs, which learning rate and scale factors to start from, and whether each modality's plain CE moves
below the untrained 5.67. What they found: the pipeline works; text and lidar learn; image, video and control did not move in 400 steps; training and unseen curves are close
(no memorization of rows, no content generalization). They do not say how the full run will end.

**Proposed rule to continue (a proposal, not a measured threshold).** (1) No non-finite batch and a falling loss for text on the GPU. (2) In a pilot of a few thousand steps on the GPU
(`pretrain_real.yaml`), the held-out plain CE of image, video and control goes below 5.67 by a clear margin (for example 0.1 nat) in `make eval-checkpoint`; if not, change the scale
factors, the learning rate or the mixture first. (3) `make gpu-bench` shows the full epoch fits the budget.

**The mixture at 100% of the text.** The multimodal rows are 0.6% of the tokens, each seen once among about 882,737 windows. Upsampling them with `hf_data.multimodal_repeat: k` (tested only for
correctness) gives, for k = 20, about 10.7% multimodal tokens (1,005,898,081 in total). Memory for tokenizing 898 M bytes was not measured; the speed is about 1 MB/s on one core (about 15 minutes).

## Scale-factor grid and pilot (section 5.7)

`python scripts/experiments/modality_scale_grid.py run` (several hours on one core; rerun to resume), then `table` and `plot`. All factors of
`configs/explore.yaml`, 50 steps, one seed, equal-length crops; the plan is saved in `docs/experiments/results/scale_grid/plans/`.
The gain is a unigram floor minus the unseen-row CE; at step 50 it is negative everywhere.

The pilot now uses audio factor 16 (a trial choice): one audio example slightly exceeds a window. Learning curves over three seeds
(400 steps): on unseen rows only image ends below its unigram floor. Short start: a higher rate lowers the overall CE but not that
of video or control. No learning rate or scale factor is validated.

The plans of the short start, the 400-step curves and the memorization scaling are written by `python scripts/experiments/pilot_plans.py` to
`docs/experiments/results/pilot_plans/`; `tests/test_pilot_plans.py` checks the saved runs against them.

One row alone: `python scripts/experiments/memorization_isolation.py run` (3 seeds; alone they memorize, sharing a window they do so more slowly; one arm with 4x the passes).

## Pretraining with one command

`python train.py` (README, "Pretrain with one command") is the entry point for Linux and Windows. It calls `kairos pretrain
configs/pretrain_real.yaml` with the batch size it measured, and adds `train.plain_ce_batches=4` so that every evaluation logs the plain
cross-entropy by modality. Without Triton it sets `KAIROS_ATTN_BACKEND=eager` and `train.compile_model=false`. The learning rate of that
configuration (8e-3) was tuned on a 30-step CPU start at batch 4; another batch size may want another rate (`--set train.lr=...`).

Resume is exact up to float noise: `last.pt` stores the epoch, the number of batches already trained on in it, the random states, and the
token counter; the epoch order is seeded (`data.seed`) and the pipeline is seeded when it is built (`train.seed`), so a new launch rebuilds
the same dataset and the same initial weights. `train.max_steps` stops a run after that many steps and leaves it resumable. The batch size
of the first launch is kept, because the position in the epoch is counted in batches; a resumed loss matches an uninterrupted run to about
1e-4 (relative), not bit for bit.

## Pushing, logging and reporting

`python train.py --push USER/REPO` pushes every checkpoint, the loss log and the final model. Before training it checks that a push can
work: `huggingface_hub`, a valid token with write access, the repo (created if needed); if nobody is logged in it starts the Hugging Face
login right there (or asks for `HF_TOKEN` when there is no terminal). Without `--push` everything stays local; with a repo set, a new
machine resumes from the Hub if it has no local checkpoint.

Every launch appends to `checkpoints/kairos-multimodal/<name>/metrics.jsonl`: the loss and learning rate of every step, and at every
evaluation the plain cross-entropy by modality on training windows and on unseen rows, with the unigram floors. These are the numbers for
the paper. `python train.py --report` packs it into `report_<name>.zip` (summary, `steps.csv`, `evals.csv`, a plot, the raw log): send that file.

Native Windows has no official Triton, so the launcher selects eager attention, turns `torch.compile` off and runs the gated DeltaNet on
its pure-PyTorch fallback: same results, slower. On Linux or WSL2, `uv sync --extra fast-attn` gives the fused kernels. The CUDA path,
Windows and the Hugging Face push have been checked only with unit tests (no GPU, no Windows machine, no Hub token were available); the
CPU smoke test, the resume and the report were run end to end.
