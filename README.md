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

> **Status**: pre-1.0. The only result so far is a set of convergence sanity checks at 1--15M parameters (BibTeX: [arXiv](https://arxiv.org/abs/2610.12495)).
> Generalization, multimodal training and any comparison with existing models are **not yet measured**. Expect breaking changes until v1.0.0.

**Kairos** is an experimental byte-level, multimodal, hybrid MoE diffusion model designed to be trained on a single local machine: bidirectional gated
**DeltaNet** + sliding-window attention over shared projections (*LiZAttention2*), block-wise **Attention Residuals**, a sparse **MoE** FFN and a
multi-scale byte **PyramidalCodec**, trained by uniform-noise denoising over one byte space shared by text, image, audio, video, lidar and control.

## What the paper shows

Tiny networks (1--15M parameters) drive the denoising loss of a fixed 440-byte sentence to zero, and several design choices turned out not
to matter at that scale: codec ranking is stable over seeds but hybrid attention is not separable from window attention alone; curriculum,
optimizer (AdamW/Muon), noise sampling and flow-matching paths gave no measurable gain. Reproduction commands, raw results and caveats:
[docs/experiments/README.md](docs/experiments/README.md).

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
uv run kairos pretrain pretrain --name d64-e7     # HF datasets -> train -> push under d64-e7/
```

To change model, data or Hub target: `uv run kairos init-config pretrain -o my.yaml`, edit it, then pass the file (`--set section.key=value` overrides any value). Other commands: `kairos --help`. Fused kernels are optional extras (`fast-attn` on CUDA/ROCm, `cpu` for plain CPU torch).

## Pretrain with one command (Linux or Windows)

```bash
python train.py            # full multimodal pretraining; the only requirement is Python 3.12+
```

The first launch creates `.venv`, installs the CUDA build of PyTorch that matches your driver, checks the GPU, downloads the datasets once and measures the batch size on the real data. Rerun the same command after any crash or stop: the run resumes from `last.pt` on the same batches and random state. `--push USER/REPO` publishes checkpoints, logs and model; `--report` packs every metric into a shareable zip.

```bash
python train.py --smoke    # 12 steps on a tiny sample, CPU is fine (~30 s)
python train.py --check    # GPU, login, data and batch size checked, nothing trained
python train.py --help     # --name, --batch-size, --max-steps, --set key=value, --force-restart, ...
```

Native Windows runs eager attention without `torch.compile` (no official Triton): same results, slower. Setup details, resume semantics and platform caveats: [docs/TRAINING.md](docs/TRAINING.md).

## Data & training

Datasets — what they are, build steps, Hub gating, GitHub mirroring, token sizes: [docs/DATASETS.md](docs/DATASETS.md). Training commands,
resume, overrides and every curriculum mode: [docs/TRAINING.md](docs/TRAINING.md). Readiness audits, ablation logs and paper audits:
[docs/experiments/](docs/experiments/README.md).

**Next step** (from the paper): a pretraining run with held-out loss per stage and modality, and a bits-per-byte comparison with Pythia-14M.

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
| `scripts/`, `docs/`, `configs/` | Tooling, documentation and experiment configs (readmes in each folder) |

## References

* Furfaro, *Kairos: Toward a Byte-Level Foundation Model for Every Modality* ([arXiv:2610.12495](https://arxiv.org/abs/2610.12495))
* Kimi Team, *Attention Residuals* ([arXiv:2603.15031](https://arxiv.org/abs/2603.15031))