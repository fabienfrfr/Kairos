# scripts/training/

| Script | Purpose | Typical entry point |
| --- | --- | --- |
| `train_gpu.py` | one-command GPU training: checks the card, picks a safe PyTorch backend and a batch size that fits the memory, then runs `kairos pretrain`; flags `--check` (no training), `--dry-run`, `--name`, `--batch-size auto\|N` | `make train-gpu`, or `python scripts/training/train_gpu.py` |

On Windows this is wrapped by `train.ps1`/`train.bat` at the repo root (`--torch-backend=auto` installs the CUDA build matching the driver); on Linux use `python train.py` at the root, which bootstraps the venv itself.