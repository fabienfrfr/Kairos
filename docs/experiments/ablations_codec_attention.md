# Codec & Attention Ablations: Tiny-Scale Overfit Sanity Checks

Reproduction, commands and environment: `README.md`. Base setup unless noted: `d_model=64`, 1 layer, MoE off, one
sentence split into 4 windows each repeated 16 times (64 examples), 600 steps, `mask_p_max=0.3`, no reweighting;
configs in `configs/ablations/`.

**Reproducibility.** §1–§10 are the previous-version runs (Oct–Nov 2026): `--seed` only chose the subset while init,
step order and masking used an unseeded global RNG, so they are **not reproducible** (hence baseline at seed 0 giving
0.227 in one run and 0.31 in another). §11–§13 and `training_algorithms.md` are fully seeded (`--seed` covers init,
step order and masking): repeated runs match bit for bit on this machine.

## 1. Seed robustness (unseeded, 3 runs; superseded by §12)

Min loss: baseline liz2 0.354 ± 0.193, attn_vanilla 0.707 ± 0.103, codec_conv_cpg8 0.075 ± 0.031,
codec_conv_dense 0.028 ± 0.007, codec_patch 0.018 ± 0.002. "Baseline beats vanilla on every seed" does not survive
§12; the codec ranking does.

## 2. Depth (`n_layers`, on baseline)

1 → 0.227 (1.98M params), 2 → 0.843, 4 → 0.368, 8* → 1.228 (*300 steps, compute budget). No monotonic trend:
codec/attention choice dominates depth here.

## 3. MoE routing top-1 vs top-2 (7 experts)

top-1 0.281, top-2 0.272: nearly identical; the notebook claim that top-1 is "slow to converge" is not supported
at this scale.

## 4. `mask_reweight_clip` (diffusion regime, on codec_conv_cpg8)

clip 3 → 0.139, 10 (default) → ~0.08–0.11, 30 → 0.249: tighter clipping helps; a looser bound lets rare low-`p`
batches' `1/p` reweighting spike the loss.

## 5. Attention window (`attnres_block_size`, on n_layers=4)

The block-aggregation windows run *across layers*, so it is a structural no-op at `n_layers=1` (confirmed bit for
bit). Size 4 / 8 / 16 all give 0.386: the effect saturates once `block_size >= n_layers`.

## 6. Codec scales (`num_scales`, on baseline)

2 → 0.430 (0.96M params), 3 → 0.308 (1.44M), 4 default → 0.227 (1.98M): monotonic at a proportional param cost; no
sign the extra scales are wasted capacity. **Patch size itself was never swept** — that is the new experiment in
`planned_experiments.md`.

## 7. Shared vs separate QKV, and DeltaNet alone (600 steps)

First reading: shared 0.227–0.369, separate 0.610–0.858, delta_only 0.400, vanilla 0.596 — "shared wins". It was
correlation, not causation (`liz2_shared_vs_separate_followup_raw.jsonl`, full per-step curves):

| Control | Shared | Separate | Verdict |
|---|---:|---:|---|
| 3000 steps, same data | 0.0011 | 0.0011 | gap gone — separate was only slower |
| 63 distinct real sentences | 2.269 | 2.285 | gap gone |
| QKV frozen after step 100 | 0.705 | 0.521 | reversed — separate wins |

The advantage was extra early gradient signal (double signal from both branches = higher effective LR). The same
artifact explains §1's `liz2` vs `attn_vanilla`: at 3000 steps vanilla reaches 0.0014 against liz2's 0.0011 — no
capacity evidence for the hybrid at this scale either.

## 8. Sequence length (`max_len`, on baseline)

64 → 1.129, 128 default → 0.227, 256 → 0.035: more context helps substantially; the task is not long-context-agnostic.

## 9. Batch size (on baseline)

1 → 0.890, 4 default → 0.227, 16 (all data every step) → 0.032: larger batches converge faster in step count.

## 10. Memory gate (`pipe.train()`, 3 epochs — absolute losses not comparable to the sections above)

without 7.512 / self cache 7.453 / random bank 7.423 (min loss): all close, 12 steps is too few for any conclusion.

## 11. Flow-matching training arms (`flow_*`, `mask_p_max=1.0`)

Arms: `flow_mdlm_control` (linear path, `1/p` clipped at 10), `flow_dfm_linear`, `flow_dfm_cubic` (plain CE).
Training losses are not comparable across arms; each run reports common yardsticks computed before weights restore:
reference CE (plain CE, linear path, `p ~ U(0,1)`) and sampling accuracy (`dfm_sample` vs entropy-bound `generate()`
at 8/16 steps). Sampling accuracy is batch-dependent — compare samplers within a run, not across arms.

### 11a. One-sentence memorization (1800 steps, seeds 0-3, paired by seed)

| Arm | reference CE | dfm 8 | gen 8 | dfm 16 | gen 16 |
|---|---:|---:|---:|---:|---:|
| `flow_mdlm_control` | 0.140 ± 0.099 | 0.812 ± 0.221 | 0.888 ± 0.131 | 0.760 ± 0.196 | 0.892 ± 0.127 |
| `flow_dfm_linear` | 0.132 ± 0.137 | 0.660 ± 0.217 | 0.831 ± 0.188 | 0.700 ± 0.219 | 0.762 ± 0.186 |
| `flow_dfm_cubic` | 0.145 ± 0.078 | 0.797 ± 0.169 | 0.906 ± 0.108 | 0.762 ± 0.178 | 0.935 ± 0.126 |

- Paired reference CE, arm minus control: linear -0.008 ± 0.065 (lower 3/4), cubic +0.005 ± 0.085 (lower 1/4): no
  detectable training-objective effect. `generate()` beats `dfm_sample` in 11 of 12 runs at each step count
  (+0.119 / +0.122 mean).

### 11b. Held-out passages (1000 steps, seeds 0-3, 48 train / 24 held-out)

| Arm | train CE | held-out CE | gap | dfm 16 | gen 16 |
|---|---:|---:|---:|---:|---:|
| `flow_heldout_mdlm_control` | 3.078 ± 0.036 | 3.494 ± 0.026 | 0.416 | 0.062 ± 0.012 | 0.148 ± 0.019 |
| `flow_heldout_dfm_linear` | 3.051 ± 0.030 | 3.526 ± 0.025 | 0.475 | 0.065 ± 0.009 | 0.155 ± 0.019 |
| `flow_heldout_dfm_cubic` | 2.997 ± 0.029 | 3.571 ± 0.030 | 0.574 | 0.064 ± 0.008 | 0.155 ± 0.021 |

- DFM arms fit training as well or better but generalize worse, in 4/4 seeds (+0.032 linear, +0.077 cubic). All
  held-out values sit near the smoothed unigram reference (3.446), far from bigram (2.927); metrics differ, so this is
  indicative only. Nothing is memorized at this budget.

### 11c. Same experiments at the tuned rate 8e-3 (`results/flow_lr0.008.json`, `results/heldout_lr0.008.json`)

| Arm | memorization CE (1800) | held-out CE | train CE (held-out run) |
|---|---:|---:|---:|
| control `1/p` | 0.082 ± 0.106 | 3.591 ± 0.045 | 3.074 ± 0.034 |
| DFM linear | 0.073 ± 0.052 | 3.675 ± 0.064 | 2.988 ± 0.062 |
| DFM cubic | 0.034 ± 0.027 | 3.805 ± 0.079 | 2.913 ± 0.144 |

No memorization effect detectable (as at 1e-3); held-out worse for both DFM arms in 4/4 seeds (+0.084 / +0.214),
train CE lower in 4/4; train-held-out gaps widen to 0.52–0.89. Sampling saturates at this rate (ties in 10-11 of 12
runs).

## 12. Seeded re-measurement of §1 and the 600-step row of §7 (seeds 0-4; dense/patch seeds 0-2)

| Config | n | min loss mean ± sd | last-100 mean | steps to ≤1.0 |
|---|---:|---:|---:|---|
| `baseline` (liz2) | 5 | 0.273 ± 0.309 | 0.387 | 187–344 |
| `attn_vanilla` | 5 | 0.336 ± 0.177 | 0.607 | 234–303 |
| `codec_conv_cpg8` | 5 | 0.054 ± 0.018 | 0.067 | 156–203 |
| `codec_conv_dense` | 3 | 0.024 ± 0.001 | 0.028 | 105–120 |
| `codec_patch` | 3 | 0.017 ± 0.001 | 0.019 | 85–88 |
| `liz2_separate_qkv` | 5 | 0.179 ± 0.098 | 0.272 | 182–268 |

- The codec ranking `patch < dense < cpg8 < depthwise` holds on every seed measured.
- `liz2` vs `vanilla`: not reproduced (min loss lower on only 3/5 seeds; means overlap).
- Shared vs separate QKV: not reproduced either (shared lower on only 2/5 seeds). The §7 first-row cause was never
  isolated (those runs were unseeded).
- Not re-run: §2–§6 sweeps, the 3000-step and frozen-QKV checks of §7. Raw curves regenerate with `--save-curve`.

## 13. Curriculum vs no curriculum (1800 steps, seeds 0-3, reference CE)

| Arm | seed 0 | seed 1 | seed 2 | seed 3 | mean ± sd |
|---|---:|---:|---:|---:|---:|
| curriculum | 0.219 | 0.015 | 0.065 | 0.204 | 0.126 ± 0.102 |
| no curriculum | 0.237 | 0.052 | 0.059 | 0.213 | 0.140 ± 0.099 |

Paired difference -0.014 ± 0.018, lower on 3/4 seeds: no detectable effect; same at 8e-3 (-0.015 ± 0.149, 2/4). No
instability without the curriculum, contrary to the informal motivation in the paper.

## Takeaways

- Codec choice dominates; depth, MoE top-k and QKV sharing barely move the needle once enough steps or real data are used.
- §7 is a worked example of correlation vs causation: treat any single-run architecture claim from this sandbox as a hypothesis.
- None of this changes production defaults (`codec_mode="conv"`, `attn_type="liz2"`): tiny memorization checks, not generalization benchmarks.
- Memory gate and `n_layers=8` remain inconclusive (too few steps / too little compute) — flagged, not resolved.
- Flow arms (§11): no training-objective effect on memorization; on unseen passages the `1/p` control is slightly better (4/4 seeds); `generate()` is above `dfm_sample`.
## 14. Codec and attention tables after the three model corrections

Source: `results/tables.json` (600 steps, minimum loss).

| Configuration | n | per-seed min loss | mean ± sd |
|---|---:|---|---|
| `baseline` | 5 | 0.00673, 0.00714, 0.00663, 0.00696, 0.00706 | 0.0069 ± 0.0002 |
| `attn_vanilla` | 5 | 0.00709, 0.00764, 0.00691, 0.00702, 0.00712 | 0.0072 ± 0.0003 |
| `codec_conv_cpg8` | 5 | 0.00692, 0.00715, 0.00675, 0.00700, 0.00662 | 0.0069 ± 0.0002 |
| `codec_conv_dense` | 3 | 0.00576, 0.00602, 0.00605 | 0.0059 ± 0.0002 |
| `codec_patch` | 3 | 0.00471, 0.00490, 0.00534 | 0.0050 ± 0.0003 |
| `liz2_separate_qkv` | 5 | 0.00657, 0.00709, 0.00681, 0.00682, 0.00674 | 0.0068 ± 0.0002 |
