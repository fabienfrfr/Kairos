"""One-command GPU training: checks the card, picks a safe backend and a batch size, then runs `kairos pretrain`.

Made for native Windows with an NVIDIA RTX 50 series card (compute capability 12.0), and valid on any CUDA GPU:
    train.bat                                  (Windows: installs everything, then calls this script)
    python scripts/training/train_gpu.py [--name NAME] [--batch-size auto|N] [--check] [--dry-run]  # --name optional: derived from the args when omitted

What it does, in order:
  1. finds the GPU and checks that this PyTorch build contains kernels for it (RTX 50 needs a CUDA 12.8 or newer build);
  2. without Triton (native Windows) it selects the eager attention and turns torch.compile off, which are the paths that need
     Triton; the gated DeltaNet then runs on its pure-PyTorch fallback, slower but correct;
  3. measures throughput and peak memory for a few batch sizes on the real data (`check_pretraining_readiness.py bench`) and keeps
     the fastest one that leaves memory to spare, unless --batch-size is given;
  4. runs `kairos pretrain <config> --no-push --name <name>`. Rerun the same command to resume from the last checkpoint.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
BENCH_SIZES = (2, 4, 8, 16, 32)  # capped at 32: the configuration was tuned at batch 4 to 16
BENCH_STEPS = 6
MEMORY_FRACTION = 0.8


def detect_gpu() -> dict | None:
    """Name, compute capability, memory and the architectures this PyTorch build was compiled for; None without a CUDA device."""
    import torch

    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(0)
    return {
        "name": props.name,
        "capability": tuple(torch.cuda.get_device_capability(0)),
        "total_mb": props.total_memory / 2**20,
        "arch_list": list(torch.cuda.get_arch_list()),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "hip": torch.version.hip,
    }


def arch_problem(gpu: dict) -> str | None:
    """A message when the installed PyTorch has no kernels for this GPU, else None."""
    if gpu.get("hip"):  # ROCm builds expose HIP through the torch.cuda namespace; no sm_* arch list applies
        return None
    major, minor = gpu["capability"]
    wanted = {f"sm_{major}{minor}", f"compute_{major}{minor}"}
    if wanted & set(gpu["arch_list"]):
        return None
    return (
        f"This PyTorch ({gpu['torch']}, CUDA {gpu['cuda']}) has no kernels for {gpu['name']} (compute capability "
        f"{major}.{minor}); it was built for {', '.join(gpu['arch_list']) or 'no GPU'}. RTX 50 series cards need a build for CUDA "
        "12.8 or newer: reinstall with `uv pip install --torch-backend=auto --reinstall torch`."
    )


def triton_available() -> bool:
    return importlib.util.find_spec("triton") is not None


def environment(triton_ok: bool, windows: bool) -> tuple[dict[str, str], list[str]]:
    """Environment variables for the child processes and the `--set` overrides that go with them."""
    env = {"PYTHONUTF8": "1"}
    overrides: list[str] = []
    if not triton_ok:
        env["KAIROS_ATTN_BACKEND"] = "eager"
        overrides.append("train.compile_model=false")
    if windows:
        overrides.append("data.num_workers=0")  # worker processes are spawned, not forked, on Windows
    return env, overrides


def pick_batch_size(results: list[dict], total_mb: float, fraction: float = MEMORY_FRACTION) -> int:
    """The measured batch size with the highest tokens per second among those that fit in `fraction` of the memory."""
    fits = [
        r
        for r in results
        if not r.get("oom") and r.get("finite", True) and (r.get("peak_cuda_mb") or 0) <= fraction * total_mb
    ]
    if not fits:
        raise RuntimeError(
            "no tested batch size fits in the GPU memory; free the GPU or train with --batch-size 1 after lowering data.max_len"
        )
    return max(fits, key=lambda r: (r["tokens_per_sec"], r["batch_size"]))["batch_size"]


def bench_command(config: str, no_compile: bool, out: Path) -> list[str]:
    cmd = [
        sys.executable, str(ROOT / "scripts" / "experiments" / "check_pretraining_readiness.py"), "bench", "--source", "hf",
        "--spec", config, "--config", config, "--batch-sizes", ",".join(map(str, BENCH_SIZES)),
        "--steps", str(BENCH_STEPS), "--out", str(out),
    ]  # fmt: skip
    return cmd + (["--no-compile"] if no_compile else [])


def train_command(config: str, name: str | None, batch_size: int, overrides: list[str]) -> list[str]:
    cmd = [sys.executable, "-c", "from kairos.cli import app; app()", "pretrain", config, "--no-push"]
    if name:
        cmd += ["--name", name]
    for item in [f"data.batch_size={batch_size}", *overrides]:
        cmd += ["--set", item]
    return cmd


def run(cmd: list[str], env_extra: dict[str, str]) -> int:
    return subprocess.run(cmd, cwd=ROOT, env={**os.environ, **env_extra}, check=False).returncode


def choose_batch_size(opts, gpu: dict, env_extra: dict[str, str], no_compile: bool) -> int:
    if opts.batch_size != "auto":
        return int(opts.batch_size)
    out = Path(opts.bench_out)
    print(f"Measuring batch sizes {list(BENCH_SIZES)} on the real data ({BENCH_STEPS} steps each)...", flush=True)
    code = run(bench_command(opts.config, no_compile, out), env_extra)
    if code != 0:
        raise SystemExit(f"the batch size measurement failed (exit code {code}); see the messages above")
    results = json.loads(out.read_text(encoding="utf-8"))["results"]
    size = pick_batch_size(results, gpu["total_mb"])
    print(f"Batch size {size} (measurements in {out}).", flush=True)
    return size


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--name",
        default=None,
        help="run name; when omitted, derived from the config (e.g. pilot-mae-transition-diffusion)",
    )
    parser.add_argument("--config", default="configs/pretrain_real.yaml")
    parser.add_argument("--batch-size", default="auto", help="'auto' measures, or a number")
    parser.add_argument("--bench-out", default="gpu_bench.json")
    parser.add_argument("--check", action="store_true", help="only check the machine and print what would run")
    parser.add_argument("--dry-run", action="store_true", help="like --check, but skip the batch size measurement")
    opts = parser.parse_args(argv)

    gpu = detect_gpu()
    if gpu is None:
        print(
            "No CUDA GPU is visible to PyTorch. On Windows, run train.bat: it installs the CUDA build of PyTorch.",
            file=sys.stderr,
        )
        return 2
    problem = arch_problem(gpu)
    if problem:
        print(problem, file=sys.stderr)
        return 2
    triton_ok = triton_available()
    env_extra, overrides = environment(triton_ok, windows=os.name == "nt")
    print(
        f"GPU: {gpu['name']} (compute capability {gpu['capability'][0]}.{gpu['capability'][1]}, {gpu['total_mb'] / 1024:.1f} GB)"
    )
    print(f"PyTorch {gpu['torch']} (CUDA {gpu['cuda']}); Triton: {'found' if triton_ok else 'not found'}")
    if not triton_ok:
        print("Without Triton: eager attention, no torch.compile, pure-PyTorch gated DeltaNet (slower, same results).")
    if opts.check or opts.dry_run:
        size = int(opts.batch_size) if opts.batch_size != "auto" else "auto"
        if opts.check and size == "auto":
            size = choose_batch_size(opts, gpu, env_extra, not triton_ok)
        print("Would run:", " ".join(train_command(opts.config, opts.name, size, overrides)))
        return 0
    size = choose_batch_size(opts, gpu, env_extra, not triton_ok)
    if opts.name:  # no --name given: the subprocess prints "run name (auto): ..." itself
        print(f"Training {opts.name}; rerun the same command to resume.", flush=True)
    return run(train_command(opts.config, opts.name, size, overrides), env_extra)


if __name__ == "__main__":
    sys.exit(main())
