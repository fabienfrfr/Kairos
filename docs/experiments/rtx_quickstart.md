# Continue on a PC with an NVIDIA RTX GPU

Continuation of `pretraining_readiness.md` on a GPU with network access. **Nothing here has been run on a GPU yet**; the
CPU numbers quoted are for comparison only. Environment and sandbox notes: `README.md`.

## 1. Install (Linux or WSL2)

```bash
git clone <your clone of the project> && cd kairos
uv sync --extra fast-attn --group dev    # CUDA PyTorch + fused DeltaNet kernels (README: NVIDIA/CUDA section)
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
echo "HF_TOKEN=hf_..." > .env            # only if the dataset repos are private or gated
```

- Without `fast-attn`, DeltaNet falls back to a pure-PyTorch path ("correct but much slower"; that is what the CPU runs
  used). The extra needs Triton, Linux only: use WSL2 on Windows. Native Windows is not covered; if you try it, install
  CUDA torch from `download.pytorch.org/whl/cu<version>` and pass `--no-compile` to the scripts below.
- Precision is automatic: bf16 on compute capability >= 8.0 (RTX 30/40), fp16 + gradient scaler otherwise (RTX 20);
  printed under `device`.

## 2. Download the datasets

```bash
make fetch-datasets    # -> data/keep-it-simple, data/keep-it-simple-multimodal
```

If the analysis sandbox also needs them, mirror to GitHub first (`share_datasets.md`).

## 3. Audit the real rows (no training, seconds)

```bash
uv run python scripts/experiments/check_pretraining_readiness.py data --source hf --max-per-modality 200
```

Prints per modality: examples, windows of 1024 tokens each example needs, tokens/example and padding share. Check that
one example fits a window with `modality_scale_factors` (or raise `data.max_len`). On synthetic rows at the default
factors: image 3 133, audio 4 024, video 4 735, lidar 2 412, control 16 012 tokens.

## 4. Measure the GPU (~a minute)

```bash
make gpu-bench    # or: ... bench --source hf --batch-sizes 4,8,16,32 --steps 50 --out results.json
```

Reports s/step, tokens/s and peak memory per batch size (`oom` where it does not fit). CPU reference: ~1 400-2 300
tokens/s on one core. Take the largest batch that fits and set it with `--set data.batch_size=N`.

## 5. Check the learning rate on real rows

```bash
for lr in 0.003 0.008 0.016; do
  uv run python scripts/experiments/check_pretraining_readiness.py train --source hf --max-per-modality 100 \
    --batch-size 8 --lr $lr --out results_lr$lr.json
done
```

Each run trains the three curriculum stages of `configs/pretrain.yaml` and prints plain CE per modality before/after,
on training windows and on the held-out split. Compare held-out values and `skipped_nonfinite` (nonzero = rate too
high). The CPU sweeps gave 4.98 (3e-3), 4.86 (8e-3), 4.86 (1.6e-2) from 5.70; the shipped 3e-4 is slower than all.

## 6. Train a sample, then the full run

```bash
make pretrain NAME=sample CONFIG=configs/pretrain_sample.yaml ARGS="--no-push --set train.lr=0.008"
make pretrain NAME=d64-e7        # full run; pushes to the Hub repo named in the config
```

`pretrain_sample.yaml` carries lr 8e-3 and the real scale factors. Set `train.warmup_frac=0.05` for a long run
(untested at this scale). Rerunning the same `NAME` resumes.

## 7. What to bring back

The `results_*.json`, the audit stdout and the bench JSON go next to the other results in `docs/experiments/results/`;
`pretraining_readiness.md` is then updated with GPU tokens/s and memory per batch size, and the rate that converges
fastest on real rows.