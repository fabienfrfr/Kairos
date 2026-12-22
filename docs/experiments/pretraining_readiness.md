# Pretraining readiness: can the model train on the project's datasets?

Question: can the model of `configs/pretrain.yaml` be trained on the multimodal dataset built for it
(`ffurfaro/keep-it-simple` text, `ffurfaro/keep-it-simple-multimodal`), and with which settings does it converge fastest?

## What could and could not be checked

- **Hugging Face is not reachable from the sandbox** (DNS failure), so the first part of this document used synthetic rows. The
  datasets were later mirrored to a GitHub branch and read from there: see "Real data" below. `python scripts/data/fetch_datasets.py`
  (`make fetch-datasets`) downloads both repos once network access exists; `configs/pretrain_sample.yaml` then trains from the
  local folders (`make sample-pretrain`). Set `HF_TOKEN` if the repos are private or gated.
- **What was run instead**: synthetic rows with the exact row schema and array shapes written by
  `scripts/pretrain/build_keep_it_simple_multimodal.py` (image 32x32x3, audio 8000 samples at 8 kHz, video 6x16x16x3, lidar
  300x4, IMU 128x3, control state/action of 16000 samples), generated as structured signals so that a loss decrease is
  possible, through the real `KairosPretrainingDataset`, model, curriculum and trainer of `configs/pretrain.yaml`.
- Offline smoke test shipped with the package: `kairos pretrain minimal --no-push` trained 400 steps over the three stages in
  about 30 s of training (70 s in total) with no skipped non-finite batch and a best epoch-average loss of 0.0408.

## Findings

1. **The pipeline trains end to end on every modality.** Text, image, audio, video, lidar, IMU and control rows tokenize,
   pack, train for three curriculum stages, evaluate, round-trip a checkpoint and generate, with no non-finite batch in any run.
2. **At the configured `max_len: 1024`, almost no multimodal example fits in one window.** With the default scale factors an
   image (32x32x3) takes about 3 100 tokens, an audio second 4 000, a video clip 4 700, a lidar scan 2 400 and a control clip
   16 000 (text and IMU stay under 200). Each example is cut into 3 to 16 windows that do not see each other. The
   `data.modality_scale_factors` setting fixes this at the cost of resolution:

   | Modality | tokens/example, default | windows | tokens/example, `{image 2, video 4, lidar 4, audio 16, control 32}` | windows |
   |---|---:|---:|---:|---:|
   | image + caption | 3 133 | 4 | 813 | 1 |
   | audio + caption | 4 024 | 4 | 1 024 | 2 |
   | video + caption | 4 735 | 5 | 343 | 1 |
   | lidar | 2 412 | 3 | 605 | 1 |
   | control | 16 012 | 16 | 2 012 | 2 |

   Audio stays at the limit and control above it. A larger `max_len` is the alternative; its cost was not measured.
3. **The token budget is dominated by control and audio**, not by the number of examples: with 14 examples per modality the
   training windows carry 44% control (IMU is folded into it), 20% audio, 16% image,
   12% lidar, 6% video and 2% text. Mixture weights should be set in tokens.
4. **The shipped learning rate is the slowest of those tried.** After 51 steps the held-out plain CE (initial value `ln 290` =
   5.67) is:

   | lr | train CE | held-out CE | non-finite batches |
   |---|---|---|---:|
   | 0.0003 | 5.687 -> 5.471 | 5.697 -> 5.479 | 0 |
   | 0.003 | 5.687 -> 4.975 | 5.697 -> 4.977 | 0 |
   | 0.008 | 5.687 -> 4.851 | 5.697 -> 4.861 | 0 |
   | 0.016 | 5.687 -> 4.835 | 5.697 -> 4.856 | 0 |

   `lr = 8e-3` is the best compromise (1.6e-2 is equal overall but worse on text, image and audio); it is also the rate
   selected by the tiny-scale sweep of `training_algorithms.md`. `configs/pretrain_sample.yaml` uses it.
5. **Held-out plain CE per modality after 51 steps** (modality share of the training tokens in the first column):

   | Modality | token share | before | 3e-4 | 3e-3 | 8e-3 | 1.6e-2 |
   |---|---:|---:|---:|---:|---:|---:|
   | TEXT | 2.3% | 5.67 | 5.46 | 5.17 | 4.99 | 5.37 |
   | IMAGE | 15.6% | 5.75 | 5.29 | 4.23 | 3.94 | 4.15 |
   | VIDEO | 6.4% | 5.56 | 5.09 | 3.65 | 3.02 | 3.06 |
   | AUDIO | 19.9% | 5.68 | 5.41 | 4.70 | 4.52 | 4.65 |
   | LIDAR | 12.0% | 5.73 | 5.46 | 5.02 | 4.98 | 4.41 |
   | CONTROL | 43.7% | 5.69 | 5.63 | 5.51 | 5.51 | 5.51 |

   Every modality improves; control (the largest share) improves least and video most.
6. **Cost on one CPU core** (batch 4 x 1024 tokens, the model of `pretrain.yaml`): 3 818 397 parameters (3 342 336 in the
   routed experts), about 3.8 s per step including evaluations, 1.7 GB peak resident memory. The configured batch of 32 was not
   measured.
7. **`pipe.check_per_modality_loss` is not a stable diagnostic.** It calls `compute_masked_diffusion_losses` with the `1/p`
   weight and no clipping, so a modality read 1 946 before training (audio) and 8.6 after in the first run of this study (not stored). This script measures plain CE on
   seeded masks instead; the method itself was not changed.

## Real data (the GitHub branch `datasets`)

The two datasets were downloaded from the branch made by `make datasets-branch` (`fetch_datasets.py --from-github`), so the results
below use the real rows. What the real data contain (`keep-it-simple-multimodal`, 6 336 rows; arrays unpacked from the `.npz`):

| Modality | rows | sources | array per row | caption (characters, median / p99 / max) |
|---|---:|---|---|---|
| image_caption | 4 500 | detection-datasets-coco 2 700, laion-relaion-coco 1 800 | `image` 32x32x3 uint8 | 62 / 974 / 1 752 |
| audio_caption | 270 | audiocaps | `audio` 8 000 float32 (1 s at 8 kHz) | 42 / 118 / 131 |
| video_caption | 250 | finevideo | `video` 6x16x16x3 uint8 | 139 / 335 / 397 |
| lidar | 216 | cosmos-transfer-lidargen | `points` 300x4 float32 | none |
| control | 1 100 | pixelbytes-optimalcontrol | `state` and `action`, 1 024 float32 each | about 143 (JSON) |

There is **no IMU row and no text row** in this dataset version (the text comes from `keep-it-simple`: 640 646 rows with columns
`prompt`, `text`, `seed_data`; in the first shard text has a median of 359 characters, p99 12 286 and maximum 123 847). This corrects the
earlier guesses from the pasted dataset cards: the longest caption is 1 752 characters (not about 42 k), control clips are 1 024
samples (not 16 000), and text is not 1.2 M characters long.

**Tokens per example on the real rows** (200 per modality, window of 1024 tokens; text is a random 1% sample):

| Modality | default scale factors | windows | `REAL_SCALE_FACTORS` | windows |
|---|---:|---:|---:|---:|
| text | 1 310 | 1.9 | 1 310 | 1.9 |
| image + caption | 3 256 | 4.0 | 936 (factor 2) | 1.2 |
| audio + caption | 4 051 | 4.0 | 551 (factor 32) | 1.0 |
| video + caption | 4 863 | 5.0 | 471 (factor 4) | 1.0 |
| lidar | 2 412 | 3.0 | 605 (factor 4) | 1.0 |
| control | 1 171 | 2.0 | 659 (factor 8) | 1.0 |

With the default factors one image, sound, clip or scan is cut into 3 to 5 windows that do not see each other. The factors I first
chose on synthetic rows (audio 16, control 32) were wrong for the real data (audio just over a window, control 275 tokens with 73%
padding); `REAL_SCALE_FACTORS` (image 2, video 4, lidar 4, audio 32, control 8) makes one example fit a window and is what
`configs/pretrain_sample*.yaml` use. Images with long captions still overflow (1.2 windows on average).

**Start of training on a real sample** (`check_pretraining_readiness.py train --source hf --max-per-modality 10 --batch-size 4`,
three curriculum stages, 30 optimizer steps, about 230 s on one CPU core, peak memory 1.7 GB; 40 training windows, held-out rows
from the datasets' own evaluation split). Plain CE (initial value `ln 290` = 5.67), no non-finite batch, checkpoint round trip
and generation work:

| lr | train CE | held-out CE | non-finite batches |
|---|---|---|---:|
| 0.003 | 5.677 -> 4.970 | 5.683 -> 4.759 | 0 |
| 0.008 | 5.677 -> 4.737 | 5.683 -> 4.483 | 0 |

Per modality after training (train / held-out; the evaluation split has no control rows):

| Modality | token share | before | lr 3e-3 | lr 8e-3 |
|---|---:|---:|---:|---:|
| TEXT | 32.6% | 5.68 | 4.20 / 4.19 | 3.83 / 3.80 |
| IMAGE | 19.4% | 5.68 | 5.55 / 5.68 | 5.72 / 5.82 |
| VIDEO | 7.9% | 5.65 | 5.48 / 5.91 | 5.48 / 6.00 |
| AUDIO | 12.4% | 5.67 | 5.03 / 5.02 | 4.85 / 4.82 |
| LIDAR | 15.0% | 5.68 | 4.40 / 4.36 | 3.36 / 3.30 |
| CONTROL | 12.7% | 5.69 | 5.98 / -- | 6.18 / -- |

- 8e-3 is better than 3e-3 overall, as on the synthetic rows.
- Text, lidar and audio learn within 30 steps. **On the held-out rows image and video end above their initial value** at both rates
  (image 5.68 and 5.82, video 5.91 and 6.00 at 3e-3 and 8e-3) and control, which has no held-out rows here, ends above it on the training
  windows (5.98 and 6.18); on the 40 training windows image and video change little (5.48-5.72). The model first fits the byte
  distribution of text; this is expected this early, it is not a learning-rate effect, and it says nothing yet about whether those
  modalities are learnable: it needs a much longer run.
- Limits: 30 steps, 10 rows per modality (60 held-out rows), one seed, CPU. The full sample of the config is about 13 000
  windows, i.e. thousands of steps per stage: too long for the CPU sandbox; that is the run to do on the GPU
  (`rtx_quickstart.md`).
- Two data-loading details found on the way: `eval_pct` and `text_pct` are **percentages** (`eval_pct: 0.01` gives a single
  evaluation example); and `text_pct: 1` takes the first 1% of the rows, which come from one source in alphabetical order, so the sample
  configs now set `text_shuffle: true` to draw the text sample at random.

## Learning curves on real rows (400 steps)

See `docs/TRAINING.md` and the figure of the paper. Memorization set: 34 windows from 8 real rows per modality; unseen rows: the next 8 rows
per modality. Plain CE per modality every 25 steps on seeded masks, final values (training / unseen / second run): text 3.54 / 3.47 / 3.54,
image 5.36 / 5.05 / 5.36, video 5.25 / 5.24 / 5.26, audio 5.01 / 4.94 / 4.84, lidar 2.88 / 2.97 / 2.12, control 6.03 / 6.01 / 5.86 (untrained 5.67).

- No memorization at this budget (training is not below unseen, except lidar by 0.09) and no content generalization (image, video and control do not move).
- **A first attempt was invalid and redone**: its unseen set had only 4 of 6 modalities because the evaluation was truncated to 8 batches of an
  unshuffled loader; the script now refuses an unseen set that misses a modality of the training set (`missing_modalities`) and covers every window.
  The first run is kept as the "second run" for the training panel only (its unseen values are not used).
- The two runs share seed, data and initial weights and differ in evaluation schedule and resume points; they diverge by float rounding (up to 0.76 nats on lidar).
  A resumed run matches an uninterrupted one only to about 1e-7 relative, the source of that rounding was not identified.

## Limits

Synthetic rows with the dataset's schema (the held-out rows share the same classes, so held-out CE is not generalization to new
content), 51 steps, one seed, one CPU core, no real data, no GPU. Convergence on the real datasets and the stability of
`lr = 8e-3` over a long run are not established; a short warmup (`train.warmup_frac`) is a precaution that was not tested
at this scale.

## Reproduce

```bash
python scripts/experiments/check_pretraining_readiness.py data --per-modality 6 --scale-factors '{}'   # tokens per modality, default factors
python scripts/experiments/check_pretraining_readiness.py train --per-modality 14 --lr 0.008 \
  --run-dir /tmp/readiness --out docs/experiments/results/pretraining_readiness_lr0.008.json   # about 200 s
```

Raw results: `results/pretraining_readiness_lr*.json` (rates 3e-4, 3e-3, 8e-3, 1.6e-2). Tests:
`tests/test_pretraining_readiness_script.py`. Environment: `docs/experiments/README.md`.

## Next steps with network access and a GPU

See `rtx_quickstart.md`: `make fetch-datasets`, then `check_pretraining_readiness.py data|bench|train --source hf` on the real
rows (the real-data reader is tested on local parquet files in the Hub layout, not on the Hub datasets themselves), then
`make sample-pretrain`.
