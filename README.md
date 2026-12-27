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

**Kairos** is an experimental byte-level, multimodal (text, image, audio, video, lidar, control), sparse-MoE diffusion model designed to be trained on a single local machine. Components: ByT5-style byte tokenizer, PyramidalCodec, LiZAttention2 (DeltaNet + sliding-window attention, shared Q/K/V/O), Attention Residuals, memory gate; objective: uniform-replacement denoising with an MAE → transition → diffusion curriculum.

![scheme](docs/architecture/kairos_architecture.svg)

> **Status**: pre-1.0 — convergence sanity checks at 1--15M parameters only ([paper](https://arxiv.org/abs/2610.12495)). Generalization and comparisons with existing models are not yet measured. Expect breaking changes until v1.0.0.

## Quick start

```bash
uv add kairos-fm && export HF_TOKEN=hf_...
uv run kairos pretrain minimal --no-push    # offline CPU smoke test (~1 min)
```

Custom configs: `kairos init-config pretrain -o my.yaml` then edit and pass the file; `--set section.key=value` overrides anything.

## Train with one command (Linux or Windows)

```bash
python train.py    # bootstraps the venv, picks the PyTorch build for your GPU, measures the batch, trains; rerun to resume
python train.py --smoke   # ~30 s CPU check     python train.py --check   # verify everything, train nothing
```

## Documentation

| Topic | Where |
|---|---|
| Architecture details | [paper](https://arxiv.org/abs/2610.12495), scheme in `docs/architecture/` |
| Datasets (build, mirroring, sizes) | [docs/DATASETS.md](docs/DATASETS.md) |
| Training commands, resume, curriculum modes | [docs/TRAINING.md](docs/TRAINING.md) |
| Experiments: reproduce the paper, logs, caveats | [docs/experiments/README.md](docs/experiments/README.md) |
| Tooling scripts | [`scripts/readme.md`](scripts/readme.md) (one readme per folder) |
| Package layout | `kairos/`: `modeling`, `attentions`, `tokenizer`, `dataset`, `pipeline`, `trainer`, `cli` |

**Next step**: a pretraining run with held-out loss per stage and modality, and a bits-per-byte comparison with Pythia-14M.