"""One-command pretraining on Linux or Windows: `python train.py`. This module holds the logic (see train.py for the bootstrap).

What a launch does, in order:
  1. finds the GPU and checks that this PyTorch build has kernels for it (an RTX 50 card needs a CUDA 12.8 or newer build);
  2. without Triton (native Windows) it selects the eager attention and turns torch.compile off; the gated DeltaNet then runs on its
     pure-PyTorch fallback, slower but correct;
  3. with --push REPO it checks that a push can work (huggingface_hub, a valid write token, the repo) and, when no one is logged in,
     starts the Hugging Face login before anything long begins;
  4. makes sure the datasets are present (a one-time download, then offline);
  5. fixes the batch size by measuring throughput and memory on the real data, then keeps it for every later launch of the same run
     (a resume needs the same batch size: the position in the epoch is counted in batches);
  6. runs `kairos pretrain`, which resumes by itself from the last checkpoint, and writes metrics.jsonl next to it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = "configs/pretrain_real.yaml"
BENCH_SIZES = (2, 4, 8, 16, 32)  # capped at 32: the configuration was tuned at batch 4 to 16
BENCH_STEPS = 6
MEMORY_FRACTION = 0.8
PLAIN_CE_BATCHES = 4  # batches per eval point for the plain CE by modality that goes into the paper
SMOKE_OVERRIDES = [
    "hf_data.text_pct=0.01", "hf_data.eval_pct=10", "hf_data.multimodal_limit=60", "data.max_len=256", "data.batch_size=2",
    "train.eval_every=4", "train.save_every=6", "train.last_ckpt_every=3", "train.eval_batches=2", "train.max_steps=12",
]  # fmt: skip


class LaunchError(Exception):
    """A problem the user can fix; its message says how."""


# ------------------------------------------------------------------ machine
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
    if {f"sm_{major}{minor}", f"compute_{major}{minor}"} & set(gpu["arch_list"]):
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


# ------------------------------------------------------------------ Hugging Face
_REPO_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+")


def ensure_hf_ready(repo_id: str, private: bool, hub=None, interactive: bool | None = None) -> str:
    """Checks that a push to `repo_id` can work and logs in first when there is no usable token. Returns the user name.

    `hub` is the huggingface_hub module (injected in tests); `interactive` says whether a terminal can ask for the token.
    """
    if not _REPO_ID.fullmatch(repo_id):
        raise LaunchError(f"--push expects user/name (for example myname/kairos-real), got {repo_id!r}")
    if hub is None:
        try:
            import huggingface_hub as hub
        except ImportError as e:
            raise LaunchError(
                "huggingface_hub is not installed: `pip install huggingface_hub`, or train without --push"
            ) from e
    if interactive is None:
        interactive = sys.stdin is not None and sys.stdin.isatty()

    def who():
        try:
            return hub.HfApi().whoami()
        except Exception as e:
            if type(e).__name__ in {"ConnectionError", "ConnectTimeout", "ReadTimeout", "OfflineModeIsEnabled"}:
                raise LaunchError("cannot reach huggingface.co: check the network, or train without --push") from e
            return None

    token = os.environ.get("HF_TOKEN") or hub.get_token()
    info = who() if token else None
    if info is None:
        if not interactive:
            raise LaunchError(
                "not logged in to Hugging Face and there is no terminal to log in from: set HF_TOKEN to a token with write "
                "access, or run `hf auth login` once, then launch again"
            )
        print(
            "Not logged in to Hugging Face. Create a token with write access at https://huggingface.co/settings/tokens, "
            "then paste it below.",
            flush=True,
        )
        hub.login(add_to_git_credential=False)
        info = who()
        if info is None:
            raise LaunchError("the Hugging Face login did not give a valid token; launch again to retry")
    try:
        hub.HfApi().create_repo(
            repo_id, private=private, exist_ok=True
        )  # what the final push needs: write access to this repo
    except Exception as e:
        raise LaunchError(
            f"{info.get('name', 'this account')} cannot write to {repo_id}: {e}. The token needs write access "
            "(and membership of the organization for an organization repo)."
        ) from e
    print(f"Hugging Face: logged in as {info.get('name')}, can push to {repo_id}.", flush=True)
    return info.get("name", "")


# ------------------------------------------------------------------ run
def load_config(config: str, overrides: list[str], name: str) -> dict:
    from .cli import _apply_overrides, _apply_run_name, _load_raw_config

    path = Path(config) if Path(config).is_absolute() else ROOT / config
    return _apply_run_name(_apply_overrides(_load_raw_config(path), overrides), name)


def run_dir_for(config: str, overrides: list[str], name: str) -> Path:
    run_dir = Path(load_config(config, overrides, name)["train"]["run_dir"])
    return run_dir if run_dir.is_absolute() else ROOT / run_dir


def _stage_mix(cfg: dict) -> list[str]:
    """Names of the curriculum stages that are actually on, derived from the merged train config."""
    train = cfg.get("train") or {}

    def epoch(key: str) -> float:
        return float(train.get(key, 0) or 0)

    # deprecated `epochs=N` rewrites the three stage keys to (0, 0, N) in TrainConfig.__post_init__
    if not any(epoch(k) > 0 for k in ("mae_epochs", "transition_epochs", "diffusion_epochs")) and epoch("epochs") > 0:
        return ["diffusion"]
    return [k.replace("_epochs", "") for k in ("mae_epochs", "transition_epochs", "diffusion_epochs") if epoch(k) > 0]


def _scope_tag(cfg: dict) -> str:
    """Pilot (<10 % of the text, a scale test) or full run (the real thing), from hf_data.text_pct."""
    pct = float((cfg.get("hf_data") or {}).get("text_pct", 0) or 0)
    return "pilot" if pct < 10 else "full"


def merged_config(config: str, overrides: list[str]) -> dict:
    """The raw config with the --set overrides applied (no run name yet); used to derive a run name."""
    from .cli import _apply_overrides, _load_raw_config

    path = Path(config) if Path(config).is_absolute() else ROOT / config
    return _apply_overrides(_load_raw_config(path), overrides or [])


def base_run_name(cfg: dict) -> str | None:
    """`<scope>-<stage1>-...` (e.g. `full-diffusion`, `pilot-mae-transition-diffusion`): what the run trains and how much data it
    sees; None when no stage is active (caller falls back to the historic default)."""
    stages = _stage_mix(cfg)
    if not stages:
        return None
    return f"{_scope_tag(cfg)}-" + "-".join(stages)


# keys whose value changing must NOT fork the run into a new folder: bookkeeping and cadence, not experiment identity
_RESUME_VOLATILE = {
    "run_dir",
    "hub_repo_id",
    "hub_private",
    "hub_push_every_ckpt",
    "max_steps",
    "epochs",  # deprecated alias of the stage keys, rewritten by TrainConfig.__post_init__
    "save_every",
    "eval_every",
    "eval_batches",
    "last_ckpt_every",
    "plain_ce_batches",
}

_MISSING = object()


def _norm(value: object) -> str:
    """JSON-safe comparable form of a config value (floats normalized, containers sorted, None and absent identical)."""
    if value is _MISSING or value is None:
        return ""
    if isinstance(value, float):
        return repr(round(value, 12))
    if isinstance(value, (dict, list)):
        import json as _json

        return _json.dumps(value, sort_keys=True)
    return str(value)


def _experiment_diff(cfg: dict, saved: dict) -> list[tuple[str, object]]:
    """Sorted `(section.key, new value)` pairs where the launch differs from the training_config.json of an existing run with
    the same name. Only keys the launch config actually sets are compared (saved defaults never match against thin yaml), and
    bookkeeping keys never count, so this answers exactly one question: is this a different experiment?"""
    sections = {
        "train": ("train_config", _RESUME_VOLATILE),
        "data": ("data_config", set()),
        "model": ("model_config", set()),
    }
    diffs: list[tuple[str, object]] = []
    for section, (saved_key, skip) in sections.items():
        mine = cfg.get(section) or {}
        theirs = saved.get(saved_key)
        theirs = theirs if isinstance(theirs, dict) else {}
        for key in sorted(mine):
            if key in skip:
                continue
            if _norm(mine[key]) != _norm(theirs.get(key, _MISSING)):
                diffs.append((f"{section}.{key}", mine[key]))
    return diffs


def _diff_suffix(diffs: list[tuple[str, object]]) -> str:
    """Compact `-key value` tags for up to two differing keys (`-lr0.003`, `-batch_size64`), plus `-x<n>` when more differ."""
    if not diffs:
        return ""

    def fmt(value: object) -> str:
        text = _norm(value)
        return text[:24] if len(text) > 24 else text

    tags = [f"{key.rsplit('.', 1)[-1]}{fmt(value)}" for key, value in diffs[:2]]
    suffix = "-" + "-".join(tags)
    return suffix + f"-x{len(diffs)}" if len(diffs) > 2 else suffix


def experiment_fork(cfg: dict, name: str) -> list[tuple[str, object]]:
    """Keys where this launch differs from `training_config.json` of the existing run folder `<run_dir>/<name>` (same-named
    previous experiment). Empty when the folder is new or already holds exactly this experiment → plain resume."""
    import json

    from .cli import TrainConfig

    train = cfg.setdefault("train", {})
    default_run_dir = TrainConfig.__dataclass_fields__["run_dir"].default
    folder = Path(train.get("run_dir") or default_run_dir).parent / name
    if not folder.is_absolute():
        folder = ROOT / folder
    saved_path = folder / "training_config.json"
    if not saved_path.exists():
        return []
    try:
        saved = json.loads(saved_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []  # unreadable config: treat as fresh rather than guessing a fork
    return _experiment_diff(cfg, saved)


def prepare_data(config: str, overrides: list[str], name: str) -> str:
    """Makes the datasets present (a one-time download into the cache) so that the training, and any resume, can run offline."""
    spec = load_config(config, overrides, name).get("hf_data") or {}
    if not (spec.get("github") or spec.get("archive_url")):
        return "datasets: read from the Hugging Face Hub by the training itself"
    from .hf_data import fetch_github

    try:
        dirs = fetch_github(
            spec.get("github"), spec.get("archive_url"), spec.get("cache_dir"), spec.get("refresh", False)
        )
    except Exception as e:
        raise LaunchError(
            f"cannot fetch the datasets ({e}); check the network, they are downloaded once then cached"
        ) from e
    return f"datasets: present in {next(iter(dirs.values())).parent}"


def pick_batch_size(results: list[dict], total_mb: float, fraction: float = MEMORY_FRACTION) -> int:
    """The measured batch size with the highest tokens per second among those that fit in `fraction` of the memory."""
    fits = [
        r
        for r in results
        if not r.get("oom") and r.get("finite", True) and (r.get("peak_cuda_mb") or 0) <= fraction * total_mb
    ]
    if not fits:
        raise LaunchError("no tested batch size fits in the GPU memory: free the GPU, or lower data.max_len with --set")
    return max(fits, key=lambda r: (r["tokens_per_sec"], r["batch_size"]))["batch_size"]


def bench_command(config: str, no_compile: bool, out: Path) -> list[str]:
    cmd = [
        sys.executable, str(ROOT / "scripts" / "experiments" / "check_pretraining_readiness.py"), "bench", "--source", "hf",
        "--spec", config, "--config", config, "--batch-sizes", ",".join(map(str, BENCH_SIZES)),
        "--steps", str(BENCH_STEPS), "--out", str(out),
    ]  # fmt: skip
    return cmd + (["--no-compile"] if no_compile else [])


def train_command(config: str, name: str, overrides: list[str], push: bool) -> list[str]:
    cmd = [sys.executable, "-c", "from kairos.cli import app; app()", "pretrain", config, "--name", name]
    cmd.append("--push" if push else "--no-push")
    for item in overrides:
        cmd += ["--set", item]
    return cmd


def run(cmd: list[str], env_extra: dict[str, str]) -> int:
    return subprocess.run(cmd, cwd=ROOT, env={**os.environ, **env_extra}, check=False).returncode


def last_step(run_dir: Path) -> int | None:
    from .metrics import last_record_per_step, read_metrics

    path = run_dir / "metrics.jsonl"
    rows = last_record_per_step(read_metrics(path)) if path.exists() else []
    return rows[-1]["step"] if rows else None


def run_completed(run_dir: Path) -> bool:
    """True when the last launch of the run ran every planned step (not stopped by --max-steps, not crashed)."""
    from .metrics import read_metrics

    path = run_dir / "metrics.jsonl"
    ends = [r for r in read_metrics(path) if r.get("event") == "end"] if path.exists() else []
    return bool(ends) and bool(ends[-1].get("completed"))


def decide_batch_size(opts, run_dir: Path, gpu: dict | None, env_extra: dict, no_compile: bool, base: list[str]) -> int:
    """The run's batch size: the recorded one on a resume, else the given one, else measured (GPU) or the config's (CPU)."""
    record = run_dir / "launch.json"
    if record.exists() and not opts.force_restart:
        saved = json.loads(record.read_text(encoding="utf-8"))["batch_size"]
        if opts.batch_size not in ("auto", str(saved)):
            raise LaunchError(
                f"this run was started with batch size {saved}: a resume needs the same one. Use --force-restart to start over."
            )
        print(f"Batch size {saved} (kept from the first launch of {opts.name}).", flush=True)
        return int(saved)
    if opts.batch_size != "auto":
        return int(opts.batch_size)
    if gpu is None:
        cfg = load_config(opts.config, base, opts.name)
        return int(cfg.get("data", {}).get("batch_size", 2))
    out = Path(opts.bench_out)
    print(f"Measuring batch sizes {list(BENCH_SIZES)} on the real data ({BENCH_STEPS} steps each)...", flush=True)
    code = run(bench_command(opts.config, no_compile, out), env_extra)
    if code != 0:
        raise LaunchError(f"the batch size measurement failed (exit code {code}); see the messages above")
    size = pick_batch_size(json.loads(out.read_text(encoding="utf-8"))["results"], gpu["total_mb"])
    print(f"Batch size {size} (measurements in {out}).", flush=True)
    return size


def parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="train.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--name",
        default=None,
        help="run name; when omitted, derived from the config: <scope>-<stages>, e.g. full-diffusion or pilot-mae-transition-diffusion; a -<key>value suffix forks off an existing same-named run whose hyperparameters differ (or smoke with --smoke)",
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--batch-size", default="auto", help="'auto' measures on the GPU, or a number")
    parser.add_argument(
        "--push", metavar="USER/REPO", help="push every checkpoint and the final model to this Hub repo"
    )
    parser.add_argument("--private", action="store_true", help="create the Hub repo as private")
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE", help="config override, e.g. train.lr=3e-3"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="12 steps on a tiny sample, CPU allowed: tests the whole chain"
    )
    parser.add_argument("--cpu", action="store_true", help="allow training without a GPU (very slow)")
    parser.add_argument(
        "--max-steps", type=int, default=None, help="stop after this many steps; launch again to continue"
    )
    parser.add_argument("--force-restart", action="store_true", help="ignore the existing checkpoint and batch size")
    parser.add_argument("--check", action="store_true", help="check everything and print the command, without training")
    parser.add_argument(
        "--report", action="store_true", help="pack the logs of the run into a zip for the paper, then exit"
    )
    parser.add_argument("--bench-out", default="gpu_bench.json")
    opts = parser.parse_args(argv)
    if not opts.name:
        derived = None
        if not opts.smoke:
            try:
                cfg = merged_config(opts.config, opts.set)
                base_name = base_run_name(cfg)
                if base_name:
                    # a folder with this name may already exist (previous launch); changed hyperparameters fork it
                    forks = experiment_fork(cfg, base_name)
                    derived = base_name + _diff_suffix(forks)
            except Exception:  # noqa: BLE001
                derived = None  # unreadable config: fall back to the historic default below
        opts.name = derived or ("smoke" if opts.smoke else "real")
        print(f"run name (auto): {opts.name} — pass --name to override")
    return opts


def main(argv: list[str] | None = None) -> int:
    opts = parse(argv)
    try:
        return launch(opts)
    except LaunchError as e:
        print(f"\nCannot continue: {e}", file=sys.stderr)
        return 2


def launch(opts: argparse.Namespace) -> int:
    base = [*(SMOKE_OVERRIDES if opts.smoke else []), *opts.set]
    if opts.max_steps:
        base.append(f"train.max_steps={opts.max_steps}")
    run_dir = run_dir_for(opts.config, base, opts.name)
    if opts.report:
        from .report import build_report

        print(f"Report: {build_report(run_dir)}")
        return 0

    gpu = detect_gpu()
    if gpu is None and not (opts.cpu or opts.smoke):
        raise LaunchError(
            "no CUDA GPU is visible to PyTorch. Check the NVIDIA driver (`nvidia-smi`), or run `python train.py --smoke` to test on "
            "the CPU, or `--cpu` to train there anyway (very slow)."
        )
    if gpu is not None:
        if problem := arch_problem(gpu):
            raise LaunchError(problem)
        print(
            f"GPU: {gpu['name']} (compute capability {gpu['capability'][0]}.{gpu['capability'][1]}, {gpu['total_mb'] / 1024:.1f} GB)"
        )
    triton_ok = triton_available()
    env_extra, auto = environment(triton_ok, windows=os.name == "nt")
    if gpu is None:
        auto = [o for o in auto if not o.startswith("train.compile_model")] + ["train.compile_model=false"]
    elif not triton_ok:
        print("Without Triton: eager attention, no torch.compile, pure-PyTorch gated DeltaNet (slower, same results).")
    overrides = [*auto, f"train.plain_ce_batches={PLAIN_CE_BATCHES}", *base]

    if opts.push:
        ensure_hf_ready(opts.push, opts.private)
        overrides += [
            f"train.hub_repo_id={opts.push}",
            "train.hub_push_every_ckpt=true",
            f"train.hub_private={str(opts.private).lower()}",
        ]
    print(prepare_data(opts.config, overrides, opts.name), flush=True)

    if opts.force_restart and (run_dir / "launch.json").exists():
        (run_dir / "launch.json").unlink()
    size = decide_batch_size(opts, run_dir, gpu, env_extra, not triton_ok, overrides)
    overrides.append(f"data.batch_size={size}")
    cmd = train_command(opts.config, opts.name, overrides, push=bool(opts.push))
    if opts.force_restart:
        cmd.append("--force-restart")
    if opts.check:
        print("Would run:", " ".join(cmd))
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    record = run_dir / "launch.json"
    if not record.exists():
        record.write_text(
            json.dumps({"batch_size": size, "name": opts.name, "config": opts.config, "push": opts.push, "overrides": overrides,
                        "gpu": gpu and gpu["name"], "torch": gpu and gpu["torch"], "started": time.strftime("%Y-%m-%d %H:%M:%S")},
                       indent=1),
            encoding="utf-8",
        )  # fmt: skip
    resumed_at = last_step(run_dir)
    print(
        f"{'Resuming ' + opts.name + ' after step ' + str(resumed_at) if resumed_at else 'Training ' + opts.name}.",
        flush=True,
    )
    code = run(cmd, env_extra)
    step = last_step(run_dir)
    if code != 0:
        print(
            f"\nTraining stopped (exit code {code}) at step {step}. Launch the same command again to resume from the last checkpoint."
        )
        return code
    if run_completed(run_dir):
        print(
            f"\nDone at step {step}. To pack the loss values for the paper: python train.py --report --name {opts.name}"
        )
    else:
        print(
            f"\nStopped at step {step} (--max-steps). Launch the same command again to continue; --report packs what exists."
        )
    return 0
