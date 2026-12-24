# Planned experiments

<!-- Ce fichier doit rester court, clair et précis : pas de prose historique ni d'explications longues. -->
<!-- Keep this file short, clear and precise: no historical prose, no long explanations. -->

Paper v2 is on arXiv (Dec 24, 2026); everything below targets v3 and has not been run yet. Done work lives in
`ablations_codec_attention.md`, `training_algorithms.md`, `flow_matching.md`, `results/`.

## High priority — do first

1. **Stride sweep overfit test** (v3 value: high — no current test touches patch size; tableau 4 sweeps S counts only).
   Config-only: baseline copied with `num_scales: 1` and `model.stride` swept ∈ {3, 5, 9, 16, 25} (= patch P). Protocol
   of §12 (seeds 0-4); metrics min loss / steps-to-≤1.0 / reference CE / params; compare at equal token counts (params ∝ P,
   positions L/P). Optional generation phase: `dfm_sample` on a fixed row set.
2. **Full train** (v3 value: high — today's results are pilots only). `configs/pretrain_full.yaml`, never launched, its
   header documents itself: 1 epoch over both datasets ≈ 883 k windows / ~27.6 k steps, lr 8e-3 + warmup, no curriculum.
   Pilot first (`pretrain_real.yaml`, 1% of text) + per-modality `eval-checkpoint`, then `make gpu-bench`. Caveat: at 100%
   text the multimodal rows are only 0.6% of tokens — decide whether to upsample via `multimodal_repeat`. Bring back:
   curves vs pilot, final CE, tokens/s vs Eq. (3).
3. **Seed reruns** of the single-run sweeps §2-§6, §8-§10 and §7's checks (v3 value: high — they feed v2 claims and tables;
   seed noise already overturned two conclusions in §7). Cheap on sandbox CPU; extend the §12 protocol.
4. **Measured throughput vs Eq. (3)** on GPU (`make gpu-bench`, ~1 min per config) — v3 value: high; v2's compute section
   is theoretical bounds and `docs/readme.md` asks for measured tokens/s.

Metric rule for all reruns: prefer steps-to-threshold over min-loss-at-fixed-steps (§7: capacity-looking gaps were speed effects).

## Medium / low priority

| Experiment | Priority | v3 value | Where |
|---|---|---|---|
| Sampler comparison on a fixed row set | Medium | Medium — fair cross-arm sampler claims; needed by item 1's generation phase | Sandbox CPU |
| `n_layers=8` + memory gate at larger budget (§10) | Low-Med | Low unless v3 claims depth or the gate (flagged limitation today) | GPU PC |
| Per-modality loss beyond the readiness pilot | Low-Med | Medium — strengthens the readiness figure/table | GPU PC |
| Optimizer/noise extensions (Lion, SOAP, NorMuon, EMA, MIRROR antithetic) | Low | Low — seed noise dominates; all arms already indistinguishable from AdamW | GPU if time |
| Isolated sweeps: grad clip, `mask_eps`, weight decay, schedule shape | Low | Low-Med — secondary knobs next to the swept LR (8e-3, Nov 25) | Sandbox CPU |
| Parameter map by modality from `learning_curves_real.json` (idea, not an experiment) | Low | Low-Med — planning tool for v3 setup choices, not a result | Analysis only |