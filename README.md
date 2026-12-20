<h1 align="center">
<p>🌀 KairosFM</p>
</h1>

<p align="center">
<a href="https://pypi.org/project/kairos-fm/">
<img alt="PyPI" src="https://img.shields.io/pypi/v/kairos-fm?color=orange&logo=pypi">
</a>
<a href="https://arxiv.org/abs/2610.12495">
<img alt="arXiv" src="https://img.shields.io/badge/arXiv-kairos-blueviolet.svg">
</a>
<a href="https://github.com/fabienfrfr/kairos">
<img alt="GitHub" src="https://img.shields.io/badge/github-fabienfrfr%2Fkairos-black?logo=github">
</a>
<a href="https://huggingface.co/ffurfaro">
<img alt="Hugging Face" src="https://img.shields.io/badge/HuggingFace-model-yellow?logo=huggingface">
</a>
</p>

<h3 align="center">
<p>Kairos Foundation Model — less parameters, more signal.</p>
</h3>

> **Status**: pre-1.0. The only result so far is a set of convergence sanity checks at 1--15M parameters
> (see the [paper](https://arxiv.org/abs/2610.12495)). Generalization, multimodal training and any
> comparison with existing models are **not yet measured**. Expect breaking changes until v1.0.0.

**Kairos** is an experimental byte-level, multimodal, hybrid MoE diffusion model designed to be trained on a
single local machine. It combines bidirectional gated **DeltaNet** and **sliding-window attention** over shared
projections (*LiZAttention2*), block-wise **Attention Residuals** (AttnRes), a sparse **MoE** feed-forward layer
and a multi-scale byte **PyramidalCodec**, trained with a uniform-noise denoising objective over one byte space
shared by text, image, audio, video, lidar and control streams.

The design target (200M total / 25M active parameters, 4 of 32 experts) is sized analytically in the paper; it
has not been instantiated or trained.

## What the paper shows

* The implementation optimizes: tiny networks drive the denoising loss of a fixed 440-byte sentence near zero.
* Codec ranking after 600 steps is stable over 5 seeded runs (patch codec 0.017 to depthwise conv codec 0.273; 3 seeds for the two largest codecs).
* The hybrid attention is not separable from window attention alone at 600 steps, and the apparent advantage of shared over separate projections (unseeded runs) did not replicate.
* The curriculum shows no detectable effect on a memorized sentence (4 seeds, two learning rates); the memory gate has no supporting result yet.
* Training algorithm (optimizer: AdamW, tuned AdamW, Muon on the backbone matrices; noise sampling: stratified, antithetic): no arm is separated from AdamW over 4 seeds at a swept learning rate. Reproduction instructions: `docs/experiments/README.md`.
* Training objective as a convergence factor: the denoising objective is a special case of discrete flow matching; on 4 seeds and at two learning rates (1e-3 and the tuned 8e-3), changing its path (linear, cubic) or dropping the `1/p` weight gave no gain on memorization and was worse on unseen passages (4/4 seeds at both rates).

```bibtex
@misc{furfaro2026kairos,
  title         = {Kairos: Toward a Byte-Level Foundation Model for Every Modality},
  author        = {Furfaro, Fabien},
  year          = {2026},
  eprint        = {2610.12495},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2610.12495}
}
```

## Architecture

![scheme](docs/architecture/kairos_architecture.svg)

* **Tokenizer**: one 290-entry byte vocabulary for every modality (ByT5-based), plus modality and octet-family streams.
* **PyramidalCodec**: parallel views of the sequence at growing patch sizes, fused after upsampling.
* **Backbone block**: pre-norm LiZAttention2 (DeltaNet + window attention, shared Q/K/V/O) and a shared-expert MoE FFN.
* **AttnRes**: learned, block-windowed aggregation of earlier layer outputs.
* **Objective**: uniform-replacement denoising with a three-stage curriculum (MAE, transition, diffusion).
* **Memory gate**: seeds each DeltaNet state from states left by earlier sequences.

## Quick start

```bash
uv add kairos-fm                                  # from PyPI
export HF_TOKEN=hf_...                            # to read the datasets and push the model
uv run kairos pretrain minimal --no-push          # offline CPU smoke test (4 sentences, ~1 min)
uv run kairos pretrain pretrain --name d64-e7     # HF datasets -> train -> push to the Hub under d64-e7/
```

`minimal` and `pretrain` are configs shipped with the package. To change the model, data or Hub target, export one,
edit it and pass the file:

```bash
uv run kairos init-config pretrain -o my.yaml
uv run kairos pretrain my.yaml --name my-run --set train.lr=3e-4
```

Other commands: `train`, `overfit`, `evaluate`, `generate`, `moe-bias-check` (see `kairos --help`). Ablation configs
live in the repository under `configs/ablations/`.

Fused DeltaNet / causal-conv1d kernels are optional (pure-PyTorch fallback otherwise):

* NVIDIA/CUDA: `uv sync --extra fast-attn`.
* AMD/ROCm: `uv sync --extra rocm --no-group cuda` (PyTorch ROCm build only); add `--extra fast-attn-rocm` to compile the fused
  kernels (needs the ROCm HIP toolchain). `fast-attn` is mutually exclusive with the ROCm extras.
* CPU only (Linux, CI): `uv sync --extra cpu --no-group cuda` installs the `+cpu` PyTorch wheel.
* Default (`uv sync`): CUDA build of PyTorch from PyPI; the `cpu` and `rocm` extras replace it, hence `--no-group cuda`.

## Train on a Windows PC with an NVIDIA GPU (one command)

```bat
train.bat
```

`train.bat` installs `uv`, Python 3.12, the CUDA build of PyTorch that matches your driver (`--torch-backend=auto`; plain PyPI has a
CPU-only torch on Windows) and this project, then runs `scripts/train_gpu.py`. That script checks that PyTorch has kernels for your
card (an RTX 50 series card, compute capability 12.0, needs a CUDA 12.8 or newer build and an NVIDIA driver 570 or newer), measures a
few batch sizes on the real data, keeps the fastest one that leaves memory to spare, and runs `kairos pretrain
configs/pretrain_real.yaml --no-push`. Rerun the same command to resume from the last checkpoint. `train.bat -Check` measures and
prints the command without training; `train.bat -BatchSize 8 -Name my_run` fixes the batch size and the run name.

Native Windows has no official Triton, so the script selects eager attention, turns `torch.compile` off and runs the gated DeltaNet on
its pure-PyTorch fallback: same results, slower. Neither path has been run on a Windows machine by the authors of this change; the
Python logic is unit-tested (`tests/test_train_gpu.py`). On Linux or WSL2 `make train` and `uv sync --extra fast-attn` give the fused
kernels.

## Data & training

1. Build the multimodal pilot dataset (resumable, pushes to
   [`ffurfaro/keep-it-simple-multimodal`](https://huggingface.co/datasets/ffurfaro/keep-it-simple-multimodal)):
   `make build-multimodal`. Two sources are gated on the Hub
   ([finevideo](https://huggingface.co/datasets/HuggingFaceFV/finevideo),
   [Cosmos-Transfer-LidarGen](https://huggingface.co/datasets/nvidia/Cosmos-Transfer-LidarGen-Example)):
   accept their terms, then `huggingface-cli login` or export `HF_TOKEN`.
2. Train with the [marimo](https://marimo.io) notebook: `make notebook` (`notebook/kairos_pretraining.py`).
   It uses `ffurfaro/keep-it-simple` (text) and `ffurfaro/keep-it-simple-multimodal`, and logs to TensorBoard.
3. Push: `pipe.push_to_hub("ffurfaro/kairos")` (native HF format, checkpoints, TensorBoard run, model card).

Training base: `make train` launches the multimodal training from `configs/pretrain_real.yaml` (lr, scale factors and data settings
chosen on the real rows), `make eval-checkpoint CKPT=...` gives the plain CE per modality of a checkpoint; commands, resume and
overrides are in `docs/TRAINING.md`.

Datasets without Hugging Face access: `make datasets-branch` publishes both datasets as a branch of this repository, and
`hf_data.github: <user>/<repo>@datasets` (see `configs/pretrain_sample_github.yaml`) or
`kairos.hf_data.load_github_datasets("<user>/<repo>@datasets")` imports them back (`docs/experiments/share_datasets.md`).

A small multimodal sample run with the settings that converged fastest (lr 8e-3 and per-modality scale factors) is
`make fetch-datasets` then `make sample-pretrain`; what was verified without the Hub, and what was not, is in
`docs/experiments/pretraining_readiness.md`.

**Next step** (from the paper): a pretraining run with held-out loss per stage and modality, and a bits-per-byte
comparison with Pythia-14M.

## Code structure

| Path | Role |
|---|---|
| `kairos/modeling.py` | `KairosConfig`, top-level model, DeltaNet/SWA blocks, MoE wiring, memory bank |
| `kairos/attentions.py` | LiZAttention2 and the sliding-window kernel |
| `kairos/tokenizer.py` | Shared byte-level multimodal tokenizer |
| `kairos/dataset.py` | Pretraining/SFT/RL dataset builders, multimodal packing |
| `kairos/pipeline.py` | Tokenizer, dataset, model, train and `push_to_hub` pipeline |
| `kairos/trainer.py` | Masked-diffusion loss and curriculum |
| `kairos/cli.py` | `kairos` command line |
| `docs/paper/` | LaTeX source of the preprint |
| `docs/experiments/` | Ablation logs and paper audits |

## References

* Furfaro, *Kairos: Toward a Byte-Level Foundation Model for Every Modality* ([arXiv:2610.12495](https://arxiv.org/abs/2610.12495))
* Kimi Team, *Attention Residuals* ([arXiv:2603.15031](https://arxiv.org/abs/2603.15031))
