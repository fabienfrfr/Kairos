# Model fixes: analysis of the runs so far (2026-12-26)

Fixes: residual codec mixers, absolute positions (unit-RMS embeddings), untied output head.

## Convergence (one repeated sentence, 600 steps; median first step below the threshold, before -> after)

| Variant | loss < 1.0 | loss < 0.1 | Mean min. loss |
|---|---|---|---|
| baseline | 204 -> 60 | 494 (2/5 seeds) -> 109 | 0.273 -> 0.007 |
| plain attention | 282 -> 62 | never -> 112 | 0.336 -> 0.007 |
| conv, 8 channels per group | 175 -> 45 | 364 -> 85 | 0.054 -> 0.007 |
| dense conv | 112 -> 41 | 205 -> 77 | 0.024 -> 0.006 |
| patch | 86 -> 45 | 156 -> 93 | 0.017 -> 0.005 |
| separate QKV | 204 -> 60 | 401 (1/5 seeds) -> 109 | 0.179 -> 0.007 |

## Unseen passages (1000 steps, 4 seeds, mean +/- sd of CE, lower is better)

| Objective | Before | After | Change |
|---|---|---|---|
| diffusion control | 3.49 +/- 0.03 | 3.68 +/- 0.10 | +0.19 |
| linear flow | 3.53 +/- 0.02 | 3.69 +/- 0.08 | +0.16 |
| cubic flow | 3.57 +/- 0.03 | 3.96 +/- 0.11 | +0.39 |

## Reading

- The goal of the overfit test is met: the fixed model converges faster and lower in every variant.
- Final loss no longer separates the codec variants; compare them by steps to a threshold.
- Unseen passages get worse by 0.16 to 0.39 nat. This is secondary for a convergence test, but larger than the seed
  spread, so the paper should report it. It comes from a tiny setup (48 training and 24 held-out passages) and says
  nothing about generalization at scale. Which fix causes it has not been tested.

## Remaining

| Experiment | State |
|---|---|
| tab:seeds, tab:qkv-sharing | done |
| tab:objective | held-out done; flow and curriculum to run |
| overfit suite (tab:overfitmm, overfitscale, overfitspeed, fig:overfitheat) | a few text runs only |
| tab:realstart | done, see below |
| tab:optarms, tab:sweeps, fig:memscale, tab:memiso, tab:scalegrid, tab:curves | to run |
| patch-size sweep with --fixes | to run |
| fig:pilots | to run (GPU advised) |

## Short start on real rows (tab:realstart, 33 steps, 2 seeds per learning rate; loss at step 33)

| Learning rate | Before | After |
|---|---|---|
| 1e-3 | 10.22 / 11.99 | 12.26 / 12.40 |
| 3e-3 | 9.56 / 11.04 | 11.55 / 11.65 |
| 8e-3 | 9.27 / 10.71 | 11.65 / 11.31 |

The fixed model starts worse here at every learning rate. The loss is not monotonic in either case (it is lowest at
step 11), and 33 steps are too few to conclude about training.

## Added: figure and flow

Figures with the three changes are kept for v3 in `docs/architecture/v3/`; the v2 paper and its figures are unchanged. Flow-matching runs: 9 of 12 runs done
(`flow.json`, per-step curves in `curves/`).
