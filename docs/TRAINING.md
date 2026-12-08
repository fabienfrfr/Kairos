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
| Check the data and the context fit | `python scripts/check_pretraining_readiness.py data --source hf --spec configs/pretrain_real.yaml` |
| Measure the GPU: seconds per step, tokens/s, memory per batch size | `make gpu-bench` |
| Small sample run (batch 4, lr 8e-3) | `make sample-pretrain` or `kairos pretrain configs/pretrain_sample_github.yaml --no-push --name sample` |
| **Pilot / real training on 1% of the text** | `make train` (= `kairos pretrain configs/pretrain_real.yaml --no-push --name real_01`) |
| **One epoch over 100% of both datasets** | `make train-full` (= `kairos pretrain configs/pretrain_full.yaml --no-push --name full_01`; read "Scope") |
| Same with overrides | `make train NAME=real_02 ARGS="--set data.batch_size=32 --set train.lr=0.003 --set hf_data.text_pct=5"` |
| Resume | rerun the same command (picks up `last.pt` of the run) |
| Start over | add `--force-restart` to `ARGS` |
| Plain CE per modality of a checkpoint | `make eval-checkpoint CKPT=checkpoints/kairos-multimodal/real_01/checkpoints/last.pt` |
| Curves | `tensorboard --logdir checkpoints` |
| Per-modality learning curves on a small real subset (memorization set vs unseen rows) | `python scripts/learning_curves.py run --steps 400 --rows 8 --eval-every 25 --work /tmp/learning_curves` (about 40 min on one CPU core; rerun the same command after a time limit to resume) |
| Plot them | `python scripts/learning_curves.py plot --data docs/experiments/results/learning_curves_real.json --replicate docs/experiments/results/learning_curves_real_replicate.json --out docs/paper/fig_learning_curves.pdf` |
| Weights of a finished run | `checkpoints/kairos-multimodal/<name>/checkpoints/best.pt` |

`ARGS` accepts any `kairos pretrain` option; `--set section.key=value` overrides a config value (JSON values accepted). Outputs go to
`checkpoints/kairos-multimodal/<name>/` (`checkpoints/last.pt` every 50 steps, the resume point, removed after a clean finish; `checkpoints/best.pt` kept by the evaluations; `tensorboard/`; `training_config.json`).

## What the config sets (`configs/pretrain_real.yaml`)

| Setting | Value | Why |
|---|---|---|
| `hf_data.text_pct`, `text_shuffle` | 1, true | a random 1% of the text (about 6 400 rows) next to all 6 336 multimodal rows; about 13 000 windows |
| `hf_data.eval_pct` | 1.0 | a percentage: about 127 held-out rows (the library default 0.001 gives a single example) |
| `data.max_len`, `stride`, `pack` | 1024, 3, true | as `pretrain.yaml` |
| `data.modality_scale_factors` | image 2, video 4, lidar 4, audio 32, control 8 | one example fits one window (`pretraining_readiness.md`) |
| `data.batch_size` | 16 | raise to what `make gpu-bench` allows |
| `train.lr` | 8e-3 | best of 3e-3 / 8e-3 on the real-data start; 3e-4 (the old default) was the slowest on synthetic rows |
| `train.warmup_frac` | 0.05 | precaution for a high rate; not tested at this scale |
| `mae_epochs`, `transition_epochs`, `diffusion_epochs` | 1, 1, 2 | the curriculum; an epoch is one pass over the windows |
| `eval_every`, `save_every`, `last_ckpt_every` | 100, 400, 50 steps | evaluation, checkpoints, resume point |
| `hub_repo_id` | null | no push; set it (and drop `--no-push`) to publish |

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
  4.1 s per step on one CPU core (about 16 hours for the whole run at batch 4: it needs the GPU), `eval` lines every 10 steps with the
  evaluation loss going 8.20 -> 6.55 over the first 40 steps.
- Rerunning the same command prints `found last.pt ... resuming` and continues from step 41.
- `make eval-checkpoint` on that checkpoint after about 60 steps gave a plain CE of 5.08 on training windows (text 4.11, image 5.58,
  video 5.59, audio 5.69, lidar 5.24, control 5.99; the held-out sample of this small check has only text and image rows).

## Scope: what each run covers, and why the small runs exist

**The datasets in full** (`python scripts/dataset_size.py`, `docs/experiments/results/dataset_size.json`; byte-level, about one token per byte):

| | rows | tokens | share of tokens |
|---|---:|---:|---:|
| text (`keep-it-simple`) | 640,646 | 898,413,041 | 99.4% |
| multimodal (`keep-it-simple-multimodal`, real scale factors) | 6,336 | 5,374,252 | 0.6% |
| total | 646,982 | 903,787,293 | about 882,605 windows of 1024 |

Text by source (bytes): cosmopedia 58.7% (100,000 rows of about 5 KB), simple-english 35.4%, opus_books en-fr 3.4%, vikidia-fr 2.6%.
Multimodal tokens: image 79%, control 13.5%, audio 2.8%, lidar 2.4%, video 2.2%.

| Run | Text used | Multimodal used | Passes | Where |
|---|---|---|---|---|
| `pretrain_full.yaml` (`make train-full`) | 100% | 100% | 1 epoch, no curriculum | GPU, to do |
| `pretrain_real.yaml` (`make train`) | random 1% (about 6 400 rows) | 100% | 4 epochs (curriculum 1/1/2) | GPU, to do |
| 400-step learning curves (paper figure) | 8 rows (0.0012% of the rows) | 8 rows per modality (image 0.18%, audio 3.0%, video 3.2%, lidar 3.7%, control 0.73%) | about 47 passes over 34 windows | **CPU** |
| 30-step start (paper table) | 10 rows | 10 rows per modality (image 0.22%, audio 3.7%, video 4.0%, lidar 4.6%, control 0.91%) | 40 windows, 30 steps | **CPU** |

Every run I made was on one CPU core, none on a GPU. Tokens seen: the 30-step start saw 122,880 tokens, 0.014% of one epoch over everything; the 400-step run saw 1,638,400 tokens, 0.18% of one epoch.
One epoch over 100% is about 882,605 windows: 55,163 steps at batch 16, 27,582 at batch 32, 13,791 at batch 64. On this CPU a step of batch 4 takes about 4.1 s (about 1 000 tokens per second),
which would be about 10 days for one epoch; the GPU throughput is what `make gpu-bench` measures, and the duration is `903,787,293 / tokens per second`.

**Why the small runs were made.** They are a pilot before an expensive run, to decide whether to continue. They check that the pipeline trains on every modality without
non-finite batches, how many context windows one example needs, which learning rate and scale factors to start from, and whether each modality's plain CE moves
below the untrained 5.67. What they found: the pipeline works; text and lidar learn; image, video and control did not move in 400 steps; training and unseen curves are close
(no memorization of rows, no content generalization). They do not say how the full run will end.

**Proposed rule to continue (a proposal, not a measured threshold).** (1) No non-finite batch and a falling loss for text on the GPU. (2) In a pilot of a few thousand steps on the GPU
(`pretrain_real.yaml`), the held-out plain CE of image, video and control goes below 5.67 by a clear margin (for example 0.1 nat) in `make eval-checkpoint`; if not, change the scale
factors, the learning rate or the mixture first. (3) `make gpu-bench` shows the full epoch fits the budget.

**The mixture at 100% of the text.** The multimodal rows are 0.6% of the tokens, each seen once among about 882,605 windows. Upsampling them with `hf_data.multimodal_repeat: k` (tested only for
correctness) gives, for k = 20, about 10.7% multimodal tokens (1,005,898,081 in total). Memory for tokenizing 898 M bytes was not measured; the speed is about 1 MB/s on one core (about 15 minutes).

## Scale factors by modality (grid, CPU sandbox)

`python scripts/modality_scale_grid.py run` (about 12 minutes on one core; rerun to resume), then `table` and `plot` (figure `docs/paper/fig_scale_grid.pdf`). Each modality is
trained alone for 50 steps (batch 2, lr 8e-3, 8 real rows, 8 others as unseen rows) at three factors. Results (`docs/experiments/results/scale_grid/`, `scale_grid_summary.json`):

| Modality | Factor | Tokens/row | Train CE start -> end | Unseen CE start -> end | Steps to half the train drop |
|---|---:|---:|---|---|---:|
| image_caption | 1 | 3293 | 5.68 -> 5.47 | 5.68 -> 5.66 | 10 |
| image_caption | 2 | 973 | 5.68 -> 5.32 | 5.68 -> 5.72 | 10 |
| image_caption | 4 | 389 | 5.69 -> 5.12 | 5.68 -> 5.95 | 20 |
| video_caption | 2 | 1364 | 5.66 -> 4.85 | 5.66 -> 6.45 | 10 |
| video_caption | 4 | 476 | 5.65 -> 4.94 | 5.65 -> 6.31 | 10 |
| video_caption | 8 | 248 | 5.63 -> 4.57 | 5.66 -> 6.23 | 20 |
| control | 4 | 1171 | 5.69 -> 5.50 | 5.69 -> 5.57 | 20 |
| control | 8 | 659 | 5.70 -> 5.49 | 5.69 -> 5.63 | 20 |
| control | 16 | 403 | 5.69 -> 5.37 | 5.69 -> 5.80 | 20 |

- Trained alone, image and video fall on the training windows (by 0.2 to 1.1 nats within 20 steps), more with coarser factors, but end at the untrained 5.67 (image, factor 1: 5.66) or above it on unseen rows: memorization of the 8 rows, no
  generalization, whatever the factor. Control moves least; its finest factor (4) is the only one below 5.67 on unseen rows (by 0.12).
- The CE per token is not comparable across factors (the number of tokens and the resolution kept change): the table says whether a modality learns, not which factor is best.
- Not done: audio, lidar and text; factors crossed with the learning rate; more than 50 steps; seeds. To extend it, edit `GRID` and `--steps` in `scripts/modality_scale_grid.py`; on a GPU this
  takes minutes. The current factors in `pretrain_real.yaml` are unchanged: the evidence is too weak to change them.

## Learning curves (CPU sandbox, 400 steps)

`scripts/learning_curves.py` trains the model of `pretrain_real.yaml` on 34 windows made from 8 real rows per modality and, every 25 steps, measures
the plain CE per modality on those windows and on the next 8 rows of each modality (never trained on). Result (`docs/paper/fig_learning_curves.pdf`,
`docs/experiments/results/learning_curves_real.json`): text and lidar fall and plateau (3.54 and 2.88 on the training windows), audio settles near 5.0,
image, video and control stay near or above the untrained 5.67, and the training and unseen curves are close (4.48 against 4.31 overall): the model has
learned the byte statistics of each modality, not the content of particular rows. A second run with another evaluation schedule differs by up to 0.76 nats
on lidar (`learning_curves_real_replicate.json`), so one curve is a single draw. The loop is deterministic step by step and resumable: the state
(`state.pt`, the cached rows `rows.pkl`) lives in `--work`; to continue an interrupted run, rerun the same command with the same `--work`. To train
longer, start a new run with a larger `--steps` (the learning-rate schedule is fixed by `--steps` when a run starts).
