# Stride sweep — analysis of the first results

> **Bug (2026-12-25): the image, video, lidar and audio results below are invalid.** The sweep set `num_scales: 1`
> but kept the base `modality_scales` table, which lists those modalities on scales 1 to 3 only: their tokens never
> reached the backbone. Fixed in `stride_overrides`; the old runs are in `results/stride_sweep/invalid_no_backbone/`
> and need to be rerun. Open question: on one image row (factor 4, lr 1e-3, seed 0) the routed single-scale model ends
> at 4.01 (P=9) and 4.51 (P=3) after 300 steps, against 1.66 at step 270 with 4 scales.
>
> **Root cause of the single-scale failure (2026-12-26, one image row, factor 4, P=1, seed 0).** Three things are each
> needed: (1) a residual in the rank-r codec mixers, (2) an absolute position embedding, (3) an output head not tied to
> the token embedding. With all three, image CE passes below 0.2 by step 180 (`c1_codec_residual_mixers`); dropping
> one leaves it at 4.87, 5.47 or 3.54 around step 90. These are patches in
> `scripts/experiments/diagnostics/diagnose_single_scale.py`, now also available as model options, off by default
> (`codec_mixer_residual`, `absolute_positions`, `tie_word_embeddings: false`; sweep flag `--fixes`). With the three fixes, image CE is
> also 0.15 at P=9 (step 300) and at P=3 (step 210), against 4.01 and 4.51 without them. Not checked with 4
> scales or on other modalities.

**Status: partial grid.** Only `image_caption`, P=3, seeds 0–1 are present. The full grid (5 modalities × {3,5,9,16,25} × seeds 0–4) still has to run; this note is a harness quality check and the baseline for the comparison to come.

## Protocol (recap)

Item 1 of `planned_experiments.md`: single-scale patch-size overfit test (`num_scales: 1`, `model.stride = P`). §12 protocol (`ablations_codec_attention.md`): one real row per modality repeated 16 times (batch 4 → 4 optimizer steps/epoch), then the next unseen row for a reference CE; 600 steps, mask p_max 0.3, no reweight, lr 1e-3, seeds 0–4. CPU-only on `pc-local` (~5 min/run at 4 threads; ~12 h for the grid sequentially, a few hours sharded per modality).

## Observed results (so far)

| Run | Steps | Train CE init → min | Held-out CE init → min → final | Unigram floor (IMAGE) | Duration |
| --- | --- | --- | --- | --- | --- |
| `image_caption_p3_seed0` | 40 (deliberately truncated smoke test) | 5.68 → 5.18 | 5.67 → 5.53 → 5.53 | 5.73 | 20 s |
| `image_caption_p3_seed1` | 600 (complete) | 5.67 → **4.07** (min at step 580, still descending) | 5.67 → 5.50 (step 80) → 6.43 | 5.73 | 299 s |

## First observations

- The harness runs end to end on CPU: delta-rule kernel fallback fix (`kairos/attentions.py`) and mask-regime override in `learning_curves.py` (backward compatible), with tests.
- At 600 steps the image modality has **not reached memorization** (train CE still 4.07, far from the <1.0 texts reach in §12), and the net gain over the unigram floor is modest (~1.6 nats). Held-out CE does not dip either: no frank overfitting yet — the model is still early in its learning phase for this modality, which may signal that the lr or the budget is insufficient *for images*.
- Consequence for stride comparison: at this stage we mainly measure "how many steps until a low CE", not just a final value; metrics to watch: min train CE, steps-to-≤1.0 (if reached), held-out min/final CE, gap to the unigram floor.

## Next

1. Launch the full grid in parallel (one process per modality).
2. Compare P ∈ {3,…,25}: step-wise CE curves, steps-to-≤1.0, seed spread; decide whether the §12 protocol (600 steps, lr 1e-3) needs adapting to images (more steps / higher lr).
3. Update this page with the full table plus per-step data (curve references from the JSONs).

Raw results (step-wise logs, per-modality CE, config of each run) live in `docs/experiments/results/stride_sweep/<mod>_p<P>_seed<S>.json`. Rerun/resume: `python scripts/experiments/run_stride_sweep.py --modality image_caption` (finished runs are skipped; checkpoints in `/tmp/opencode/stride_sweep/`).