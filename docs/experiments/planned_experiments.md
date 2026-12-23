# Planned experiments

Only what is still open lives here; done work stays in its own logs (`ablations_codec_attention.md`,
`training_algorithms.md`, `flow_matching.md`, `results/`). Dates below are commit dates from git.

## Done, previous paper version

- Single-run sweeps §1–§10 of `ablations_codec_attention.md`: October–November 2026 (unseeded — the seed only chose
  the subset; §12 of Nov 25 replaces §1 and the 600-step row of §7).
- Seeded re-measurements (§12–§13), flow-matching arms (§11, evaluated Nov 18, re-run seeded Nov 25) and
  `training_algorithms.md`: since Nov 25, 2026. Current baseline for new runs.
- Readiness on real rows and learning curves (`pretraining_readiness.md`): Nov 27 – Dec 2, 2026. Superseded the
  synthetic-row checks; not part of v1/v2 tables except the readiness figure.

## New (Dec 2026): single-scale direct stride sweep — overfit test

Overfit test on the existing harness, no new code: same one-sentence memorization setup as `ablations_codec_attention.md`
§12 (`kairos overfit configs/ablations/<name>.yaml --steps 600 --mask-p-max 0.3 --no-mask-reweight --seed N`, seeds 0–4,
or 0–2 where dense runs are slow), baseline config copied with `model.num_scales: 1` and `model.stride` swept directly
(= patch size P, since S=1 gives `patch_sizes = [P]`; try 3, 5, 9, 16, 25). Purpose: which compression granularity
matters most, and what a fixed-stride read adds over plain input compression. No current test touches patch size —
tableau 4 sweeps S counts only, and the defaults (stride 3, S=4) were never tuned.

- Metrics per run: min loss, steps to ≤1.0, reference CE (as §12), plus params per config.
- Confounds to report: encoder+decoder params grow ∝ P; backbone positions become L/P. Compare at equal token counts.
- Router auto-clips to scale 0 with S=1; no `modality_scales` edit needed. Do not confuse with `data.stride`.
- Generation phase (if pursued): `dfm_sample` on a fixed row set across sizes — masked CE alone is not comparable
  across granularities, and sampling accuracy depends on the batch drawn (README limits).

## Still open from earlier sweeps

- Seed reruns of the single-run sweeps (§2–§6, §8–§10) and the 3000-step / frozen-QKV checks of §7 (previous version):
  the seed noise floor is large enough that they could shift.
- `n_layers=8` and the memory gate need a larger budget than the sandbox allowed (§10, previous version).
- Sampler comparison on a fixed row set.
- Not implemented/tested: complementary-mask antithetic sampling, weight averaging, Lion/SOAP/NorMuon, isolated sweeps of
  LR / grad clip / `mask_eps` / weight decay / schedule shape, measured throughput vs Eq. (3) on GPU, per-modality loss
  beyond the readiness pilot.
- Idea: parameter map by modality from `results/learning_curves_real.json` to guide factors, mixture weights and lr.

## Metric reminder

Prefer steps-to-threshold over min-loss-at-fixed-steps for any rerun: the QKV and liz2 cases showed capacity-looking
gaps that were speed effects (§7).