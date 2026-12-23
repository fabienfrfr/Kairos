# Training algorithms: optimizer and noise sampling (seeded, tiny scale)

Question: does the training algorithm change how fast the tiny network memorizes one sentence, with architecture and
objective fixed? Arms are configs in `configs/ablations/`: `train_adamw` (control), `train_adamw_tuned` (better betas/
weight decay + warmup), `train_muon_hybrid` (Muon on 2D backbone matrices, AdamW elsewhere), `train_stratified` (one
`t` per stratum of width `1/B`), `train_antithetic` (`(t, 1-t)` pairs across rows). Implementation: `make_optimizer`,
`make_scheduler`, noise sampling in `kairos/trainer.py`; tests in `tests/test_trainer.py`, `tests/test_pipeline.py`.

Protocol (`python scripts/experiments/run_training_algorithms.py sweep|final|report`, resumable; raw results appended
to `results/training_algorithms.jsonl`):

1. **Sweep**: AdamW / tuned / Muon over lr 5e-4 … 3.2e-2, seeds 9-10, 600 steps, full masking with `1/p` weight; keep
   the rate with the lowest mean reference CE (ties go to the lower rate). The grid was extended once because every arm
   chose its upper edge on the first pass. Selected rate: **8e-3 for all three optimizers**.
2. **Final**: five arms, seeds 0-3, 1800 steps, at 8e-3 (noise-sampling arms reuse the AdamW rate).
3. **Report**: reference CE (plain CE, linear path, `p ~ U(0,1)`, on the memorized subset before weights restore), paired
   differences to `train_adamw`.

## Results

Sweep (mean reference CE over seeds 9-10): best values 0.054 (adamw), 0.058 (tuned), 0.050 (muon) — the three
optimizers are indistinguishable at their best rate; the grid is noisy across only two seeds (adamw: 0.121 at 3.2e-2
but 0.431 at 1.6e-2).

Final runs (1800 steps, 8e-3):

| Arm | mean ± sd | paired difference to AdamW |
|---|---:|---|
| `train_adamw` | 0.082 ± 0.106 | — |
| `train_adamw_tuned` | 0.052 ± 0.065 | -0.030 ± 0.105 (lower on 3/4) |
| `train_muon_hybrid` | 0.052 ± 0.050 | -0.030 ± 0.061 (lower on 3/4) |
| `train_stratified` | 0.069 ± 0.045 | -0.013 ± 0.112 (lower on 2/4) |
| `train_antithetic` | 0.136 ± 0.124 | +0.054 ± 0.159 (lower on 2/4) |

- **No arm is separated from AdamW**: every paired difference is smaller than its sd, and the seed spread (reference CE
  near 1e-3 on some seeds, 0.05-0.29 on others for the same arm) is as large as the between-arm differences.
- Generation accuracy is not compared across arms: the batch depends on the random state the arm consumed, so values
  reflect which windows were drawn (see README limits).
- The `flow_*` and curriculum runs used an unswept 1e-3 (`ablations_codec_attention.md` §11); §11c repeats them at 8e-3.

Open items from this line (other optimizers, weight decay / warmup sweeps, MIRROR-style antithetic masking, EMA) are in
`planned_experiments.md`. Literature context: Muon is ~2x AdamW compute-efficient at billion scale (Liu et al. 2025);
the noise-sampling arms are motivated by variance reduction for masked diffusion (arXiv 2511.18159) and clipped
schedules (BD3-LM). Nothing here tests those claims at scale.