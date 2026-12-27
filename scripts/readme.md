# scripts/

Tooling around the Kairos package: dataset plumbing, experiment runners and launchers. The library itself is `kairos/`; the canonical entry points are `train.py` (root) and the `Makefile` targets, which wrap most of these scripts.

| Folder | Contents |
| --- | --- |
| [data/readme.md](data/readme.md) | dataset download, GitHub/HF mirroring, size measurement |
| [experiments/readme.md](experiments/readme.md) | readiness checks, learning curves, pilot studies, overfit suite, exploration, paper tables/figures |
| [training/readme.md](training/readme.md) | `train_gpu.py`, the one-command GPU launcher |
| [setup/readme.md](setup/readme.md) | CPU-only torch installer for limited sandboxes |
| [exploration/](exploration/) | importable building blocks (example measures, planning, curve analysis); no script of its own |
| [pretrain/](pretrain/readme.md) | builders of keep-it-simple and keep-it-simple-multimodal |
| [instruct-tool/](instruct-tool/readme.md) | instruction-dataset merge tooling |

Conventions: run scripts with `uv run python scripts/<folder>/<script>.py` (or through the matching `make` target); tests import them by injecting the folder into `sys.path`; comments and docstrings in English.