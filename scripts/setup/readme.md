# scripts/setup/

| Script | Purpose | Typical entry point |
| --- | --- | --- |
| `setup_limited_sandbox_torch.sh` | installs CPU-only PyTorch without NVIDIA wheels plus stub CUDA libraries, for sandboxes with no usable GPU; creates `$HOME/venv`, then run `source "$HOME/torch_env.sh"` | manual run (see tests/test_setup_script.py) |

Checked by `tests/test_setup_script.py`.