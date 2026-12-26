# Pretraining readiness

Question: can the model of `configs/pretrain.yaml` train on `ffurfaro/keep-it-simple{,-multimodal}`, and with which
settings does it converge fastest? Hugging Face is not reachable from the analysis sandbox; data is mirrored via GitHub
(`share_datasets.md`). Environment and commands: `README.md`.

## Conclusions (confirmed on both schema-shaped synthetic rows and real rows)

- **lr 8e-3 is the best compromise.** The shipped default (3e-4) is the slowest of those tried; 1.6e-2 ties overall but
  is worse on text, image and audio. Same choice as the optimizer sweep of `training_algorithms.md`.
  `configs/pretrain_sample.yaml` uses it; set `train.warmup_frac=0.05` as an untested precaution for long runs.
- **Per-modality scale factors are needed.** The defaults cut audio and control into 3-5 windows that never see each
  other; `REAL_SCALE_FACTORS` (image 2, video 4, lidar 4, audio 32, control 8) makes one example fit one window of
  1024 tokens. Images with long captions still overflow (~1.2 windows on average).
- **The token budget is dominated by control (44%) and audio (20%), not by the number of examples.** Mixture weights
  should be set in tokens.
- **No memorization at 400 steps** (8 real rows per modality, plain CE every 25 steps on seeded masks): training is not
  below unseen except lidar (-0.09); image, video and control do not move. Expected this early; it says nothing about
  whether those modalities are learnable — that needs a much longer run (`rtx_quickstart.md` on GPU).
- `pipe.check_per_modality_loss` is **not** a stable diagnostic (it uses the unclipped `1/p` weight: audio read 1 946
  before training in an early run). Use this script's plain CE on seeded masks instead.

## Real-data facts (they correct earlier guesses from the dataset cards)

- `keep-it-simple-multimodal` (6 336 rows): image_caption 4 500, control 1 100, audio 270, video 250, lidar 216.
  **No IMU row and no text row** in this version; text comes from `keep-it-simple` (640 646 rows).
- Longest caption is 1 752 characters (not ~42 k); control clips are 1 024 samples each (`state` + `action`, not 16 000);
  text maximum is 123 847 characters.
- `eval_pct` and `text_pct` are **percentages**; the default `text_pct` takes the first N% of rows, which come from one
  source in alphabetical order — so the sample configs set `text_shuffle: true`.

## Reproduce

```bash
python scripts/experiments/check_pretraining_readiness.py data --per-modality 6 --scale-factors '{}'   # tokens/windows per modality
python scripts/experiments/check_pretraining_readiness.py train --source hf --max-per-modality 10 --batch-size 4 \
  --lr 0.008 --out docs/experiments/results/pretraining/pretraining_real_lr0.008.json                            # ~230 s on CPU
python scripts/experiments/learning_curves.py run --steps 400 --rows 8 --eval-every 25               # ~40 min, resumable
```

Raw results: `results/pretraining/pretraining_readiness_lr*.json`, `results/pretraining/pretraining_real_*.json`,
`results/learning_curves/learning_curves_real*.json`. Tests: `tests/test_pretraining_readiness_script.py`. The two learning-curve runs
share seed, data and initial weights and differ only in evaluation schedule and resume points; they diverge by float
rounding (up to 0.76 nats on lidar) — resumed runs match an uninterrupted one only to ~1e-7 relative.