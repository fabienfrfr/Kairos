#!/usr/bin/env python3
"""One command to pretrain KairosFM on Linux or Windows. All you need is Python 3.12 or newer.

    python train.py                       full multimodal pretraining (configs/pretrain_real.yaml), resumes by itself
    python train.py --push USER/REPO      also push every checkpoint and the final model to the Hugging Face Hub
    python train.py --smoke               12 steps on a tiny sample (CPU is fine): tests the whole chain
    python train.py --check               check the GPU, the login, the data and the batch size without training
    python train.py --report              pack the loss values of the run into a zip for the paper

The first launch creates .venv and installs uv, the CUDA build of PyTorch that matches your driver and this project (a few GB,
once). Rerun the same command after any crash: the run continues from its last checkpoint, at the same step, with the same batches.
Run `python train.py --help` for the other options.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
STAMP = VENV / ".kairos_installed"
MIN_PYTHON = "3.12"


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def ready() -> bool:
    """True when this interpreter can already import torch and kairos."""
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "kairos", "typer", "datasets"))


def fingerprint() -> str:
    return hashlib.sha256((ROOT / "pyproject.toml").read_bytes()).hexdigest()


def sh(cmd: list[str], what: str) -> None:
    print(f"$ {' '.join(map(str, cmd))}", flush=True)
    if subprocess.run(cmd, cwd=ROOT, check=False).returncode != 0:
        sys.exit(f"\n{what} failed (see above).")


def bootstrap() -> Path:
    """Creates .venv with uv and installs PyTorch (CUDA build chosen from the driver) and the project; returns its python."""
    py = venv_python()
    if py.exists() and STAMP.exists() and STAMP.read_text() == fingerprint():
        return py
    uv = shutil.which("uv")
    if uv is None:  # a throw-away environment only to get uv, so that no system package is touched
        tool = ROOT / ".venv-uv"
        sh(
            [sys.executable, "-m", "venv", str(tool)],
            "creating a virtual environment (on Debian or Ubuntu: apt install python3-venv)",
        )
        tool_py = tool / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        sh([str(tool_py), "-m", "pip", "install", "--quiet", "uv"], "installing uv")
        uv = str(tool / ("Scripts/uv.exe" if os.name == "nt" else "bin/uv"))
    if not py.exists():
        sh(
            [uv, "venv", "--python", MIN_PYTHON, str(VENV)],
            f"creating .venv (Python {MIN_PYTHON}; uv downloads it if needed)",
        )
    env_hint = {} if (ROOT / ".git").exists() else {"SETUPTOOLS_SCM_PRETEND_VERSION": "0.0.0"}
    os.environ.update(env_hint)
    # --torch-backend=auto reads the NVIDIA driver and picks the matching CUDA build (plain PyPI has a CPU-only torch on Windows)
    sh([uv, "pip", "install", "--python", str(py), "--torch-backend=auto", "torch"], "installing PyTorch")
    sh([uv, "pip", "install", "--python", str(py), "--torch-backend=auto", "-e", "."], "installing the project")
    STAMP.write_text(fingerprint())
    return py


def main() -> int:
    if os.environ.get("KAIROS_BOOTSTRAPPED") != "1" and not ready():
        py = bootstrap()
        env = {**os.environ, "KAIROS_BOOTSTRAPPED": "1"}
        return subprocess.run(
            [str(py), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT, env=env, check=False
        ).returncode
    os.chdir(ROOT)
    from kairos.launch import main as launch

    return launch(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
