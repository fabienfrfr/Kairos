"""Thin, declarative wrapper: tokenizer -> dataset -> model -> optimizer/scheduler -> train."""

from __future__ import annotations

import copy
import datetime
import importlib.util
import itertools
import json
import math
import os
import pickle
import random
import subprocess
import sys
import time
import warnings
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from transformers import TrainingArguments

from .attentions import ATTN_IMPL as _ATTN_IMPL
from .attentions import CAUSAL_CONV1D_BACKEND as _CAUSAL_CONV1D_BACKEND
from .attentions import DELTA_RULE_BACKEND as _DELTA_RULE_BACKEND
from .dataset import (
    KairosPretrainingDataset,
    diagnose_built_dataset,
    diagnose_control_alternation,
    diagnose_multimodal_examples,
    find_rows_with_modality,
    plot_tokenized_row,
    preview_tokenized_examples,
)
from .metrics import MetricsLog, plain_ce_by_modality, unigram_floors
from .modeling import KairosConfig, KairosDiffusionFM, KairosMultiCache, gate_memory_bank
from .stability import (
    NonFinitePolicy,
    cache_is_finite,
    optimizer_step,
    sanitize_cache,
    step_consensus,
    warn_skipped,
)
from .tokenizer import KairosTokenizer, Modality
from .trainer import (
    FLOW_PATHS,
    MASK_SAMPLINGS,
    NOISE_KINDS,
    OPTIMIZERS,
    KairosDiffusionTrainer,
    compute_masked_diffusion_losses,
    dfm_euler_step,
    make_diffusion_mask,
    make_optimizer,
    make_scheduler,
    stage_mask_schedule,
    update_moe_bias,
)
from .utils import (
    DetailedMemoryReport,
    ModuleTimeReport,
    TrainingSummary,
    benchmark_step_time,
    detailed_memory_report,
    locate_first_nonfinite_module,
    parse_autotune_line,
    profile_module_time,
    relay_autotune_output,
    training_summary,
)


@dataclass
class DataConfig:
    multimodal_examples: list | None = None
    multimodal_path: str | None = None
    text_examples: list | None = None
    max_len: int = 1024
    stride: int = 3
    batch_size: int = 8
    shuffle: bool = True
    seed: int = 0  # shuffle seed: the order of an epoch is a pure function of (seed, epoch), which a resume relies on
    drop_last: bool = True
    pack: bool = False  # concatenate examples before windowing (see KairosPretrainingDataset)
    # None: min(4, os.cpu_count()-1) if batch_size > 1 else 0; override (e.g. 0) if memory-tight.
    num_workers: int | None = None
    # per-modality-key encode_* scale_factor override; unset keys use tokenizer defaults
    modality_scale_factors: dict | None = None


class _SeededSampler(torch.utils.data.Sampler):
    """Single-process shuffling whose order is a pure function of (seed, epoch), so a resumed run sees the same batches."""

    def __init__(self, size: int, seed: int = 0, shuffle: bool = True):
        self.size, self.seed, self.shuffle, self.epoch = size, seed, shuffle, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        if not self.shuffle:
            return iter(range(self.size))
        generator = torch.Generator()
        generator.manual_seed(self.seed * 1_000_003 + self.epoch)
        return iter(torch.randperm(self.size, generator=generator).tolist())

    def __len__(self) -> int:
        return self.size


def _seed_everything(seed: int) -> None:
    """Seeds python, numpy and torch: the data building and the initialization used the unseeded global generators."""
    import numpy as np

    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)  # also seeds every CUDA device


def _numpy_state(state: tuple) -> tuple:
    """numpy's generator state with the key array as a list, so torch.load(weights_only=True) accepts it."""
    return (state[0], state[1].tolist(), *state[2:])


def _rng_state() -> dict:
    """Every random generator a training step draws from (masks, dropout, noise)."""
    import numpy as np

    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "python": random.getstate(),
        "numpy": _numpy_state(np.random.get_state()),
    }


def _set_rng_state(state: dict) -> None:
    import numpy as np

    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    random.setstate(state["python"])
    name, keys, *rest = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), *rest))


@dataclass
class TrainConfig:
    lr: float = 3e-4
    optimizer: str = "adamw"  # adamw, or muon_hybrid (Muon on 2D backbone matrices, AdamW elsewhere)
    weight_decay: float = 0.01  # decoupled; applied by both optimizers
    adam_betas: tuple = (0.9, 0.999)  # AdamW part
    warmup_frac: float = 0.0  # linear warmup share of the total steps before the cosine decay
    mask_sampling: str = "uniform"  # uniform, stratified or antithetic draws of the noise level t
    noise_kind: str = "uniform"  # corruption: uniform random byte or an explicit <MASK> token
    # epochs (deprecated): if set, means diffusion_epochs=epochs, mae/transition=0.
    epochs: int | None = None
    # single-pipeline MAE -> transition -> diffusion; see trainer.stage_mask_schedule
    mae_epochs: int = 1  # stage 1: fixed-rate corruption at mask_mae_p_max, no reweighting
    transition_epochs: int = 1  # stage 2: linear ramp from the MAE values to the diffusion targets
    diffusion_epochs: int = 1  # stage 3: full masked-diffusion at mask_p_max/mask_reweight
    save_every: int = 200
    last_ckpt_every: int = 20  # deprecated: last.pt is now rewritten at every step; kept for config compatibility
    eval_every: int = 0  # explicit step-based cadence; 0 = derive from eval_every_epochs instead
    eval_every_epochs: float | None = 0.5  # cadence in epochs; ignored if eval_every > 0
    eval_at_start: bool = True  # also evaluate once before the first training step
    seed: int = (
        0  # seeds python, numpy and torch when the pipeline is built (same data and initial weights at every launch)
    )
    max_steps: int | None = (
        None  # stop after this many optimizer steps; the run stays resumable (smoke tests, time boxes)
    )
    plain_ce_batches: int = (
        0  # >0: each eval point also logs the plain CE by modality on this many training and unseen batches
    )
    floor_windows: int = 2000  # windows used to fit and score the unigram floors logged at the start of a fresh run
    eval_batches: int = 2  # eval batches per evaluation, capped; keep small
    grad_clip: float = 1.0
    mask_eps: float = 1e-3  # floor of masked-diffusion rate p; CE/p variance grows as this shrinks
    mask_p_max: float = 1.0  # diffusion-stage (target) ceiling of p
    mask_reweight: bool = True  # diffusion-stage (target): divide CE by p
    mask_path: str = "linear"  # DFM scheduler of p (linear or cubic); see trainer.FLOW_PATHS
    mask_reweight_clip: float | None = 3.0  # caps 1/p weight; bounds variance from rare low-p rows
    mask_mae_p_max: float = 0.3  # MAE-stage fixed-ish corruption ceiling (cheap/stable to optimize)
    mask_mae_reweight: bool = False  # MAE-stage: plain CE, no 1/p variance blowup
    octet_loss_weight: float = 1.0  # weight of the octet-family loss
    moe_bias_update_rate: float = 1e-3  # DeepSeek-V3-style aux-loss-free MoE balancing step; 0 disables
    moe_aux_loss_weight: float = 0.0  # classic Switch-style load-balancing loss weight; 0 disables (default)
    # train-time self-conditioning rate; 0.0 disables it (generate() then sees OOD input).
    self_conditioning_prob: float = 0.5
    max_consecutive_nan: int = 50  # abort with a diagnosis instead
    run_dir: str = "checkpoints/kairos-multimodal/run_01"
    device: str | None = None  # None -> auto
    report_to: list = field(default_factory=list)
    hub_repo_id: str | None = None  # set to also push each checkpoint
    hub_push_every_ckpt: bool = False  # requires hub_repo_id; pushes checkpoints
    hub_private: bool = False
    hub_subfolder: str | None = None  # push under repo_id/<subfolder>
    compile_model: bool = True  # torch.compile(model_forward); memory measurement bypasses it
    amp_dtype: str | None = None  # None=auto (bf16 whenever supported); "bf16"/"fp16" forces it

    def __post_init__(self):
        if self.epochs is not None:
            self.mae_epochs = 0
            self.transition_epochs = 0
            self.diffusion_epochs = self.epochs
        for name in ("mae_epochs", "transition_epochs", "diffusion_epochs"):
            if getattr(self, name) < 0:
                raise ValueError(f"TrainConfig.{name} must be >= 0, got {getattr(self, name)}")
        self.epochs = self.mae_epochs + self.transition_epochs + self.diffusion_epochs
        if self.epochs <= 0:
            raise ValueError(
                "TrainConfig needs at least one epoch: mae_epochs + transition_epochs + "
                f"diffusion_epochs must be > 0, got {self.epochs}"
            )
        self.adam_betas = tuple(self.adam_betas)
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"TrainConfig.optimizer must be one of {OPTIMIZERS}, got {self.optimizer!r}")
        if self.noise_kind not in NOISE_KINDS:
            raise ValueError(f"TrainConfig.noise_kind must be one of {NOISE_KINDS}, got {self.noise_kind!r}")
        if self.mask_sampling not in MASK_SAMPLINGS:
            raise ValueError(f"TrainConfig.mask_sampling must be one of {MASK_SAMPLINGS}, got {self.mask_sampling!r}")
        if self.mask_path not in FLOW_PATHS:
            raise ValueError(f"TrainConfig.mask_path must be one of {sorted(FLOW_PATHS)}, got {self.mask_path!r}")
        if self.amp_dtype is not None and self.amp_dtype not in ("bf16", "fp16"):
            raise ValueError(f"TrainConfig.amp_dtype must be None, 'bf16', or 'fp16', got {self.amp_dtype!r}")


def _consecutive_run_lengths(ids: torch.Tensor) -> dict[int, int]:
    """Maps each distinct id to the length of its longest run of."""
    if ids.numel() == 0:
        return {}
    values = ids.tolist()
    longest: dict[int, int] = {}
    current_id, current_len = values[0], 1
    for v in values[1:]:
        if v == current_id:
            current_len += 1
        else:
            longest[current_id] = max(longest.get(current_id, 0), current_len)
            current_id, current_len = v, 1
    longest[current_id] = max(longest.get(current_id, 0), current_len)
    return longest


def _bf16_hardware_available() -> bool:
    """True on real bf16 tensor cores: Ampere+ on CUDA, or any bf16-capable ROCm GPU."""
    if not torch.cuda.is_available():
        return False
    try:
        if not torch.cuda.is_bf16_supported():
            return False
        if torch.version.hip is not None:
            return True  # ROCm: trust is_bf16_supported() alone, no SM-style capability check
        return tuple(torch.cuda.get_device_capability(0)) >= (8, 0)
    except Exception:  # noqa: BLE001 - any broken/mismatched/mocked CUDA stack: assume no fast path
        return False


def _resolve_amp_dtype(amp_dtype_override: str | None, bf16_supported: bool) -> torch.dtype:
    """Picks the CUDA autocast dtype: override wins; else bf16 if supported, fp16 as the fallback."""
    if amp_dtype_override == "bf16":
        return torch.bfloat16
    if amp_dtype_override == "fp16":
        return torch.float16
    return torch.bfloat16 if bf16_supported else torch.float16


def _compile_backend_available() -> bool:
    """Whether torch.compile should be attempted; a seam tests can monkeypatch for CPU."""
    return torch.cuda.is_available() and importlib.util.find_spec("triton") is not None


def init_distributed() -> bool:
    """Initializes the torch.distributed process group from torchrun env vars; True if DDP."""
    if dist.is_available() and not dist.is_initialized() and "WORLD_SIZE" in os.environ:
        # NCCL is the fast path, but some Windows CUDA builds ship without it; gloo still works
        backend = "nccl" if torch.cuda.is_available() and dist.is_nccl_available() else "gloo"
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=30))
        return True
    return False


def launch_ddp(
    model_config,
    data_config,
    eval_data_config,
    train_config,
    n_proc=None,
    wait: bool = True,
    resume: bool = True,
    action: str = "train",
    action_kwargs: dict | None = None,
):
    """Spawns a fresh pipeline via torchrun; one GPU per rank (flex + memory gate work)."""
    # Configs are pickled to run_dir/ddp_job; pass fresh copies (post-build DataConfig is emptied).
    run_dir = Path(train_config.run_dir)
    job_dir = run_dir / "ddp_job"
    job_dir.mkdir(parents=True, exist_ok=True)
    with (job_dir / "configs.pkl").open("wb") as f:
        pickle.dump((model_config, data_config, eval_data_config, train_config), f)
    with (job_dir / "job.pkl").open("wb") as f:
        pickle.dump({"action": action, "resume": resume, "kwargs": action_kwargs or {}}, f)
    n_proc = n_proc or (torch.cuda.device_count() or 1)
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={n_proc}",
        "--rdzv-backend=c10d",
        str(Path(__file__).parent / "_entry_ddp.py"),
        str(job_dir),
    ]
    log_path = run_dir / f"{action}_ddp.log"
    with log_path.open("ab") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, text=True)
        if wait and proc.wait() != 0:
            raise RuntimeError(f"DDP {action} failed (see {log_path})")
    return proc


class KairosMultimodalPipeline:
    def __init__(
        self,
        model_config: KairosConfig,
        data_config: DataConfig,
        train_config: TrainConfig,
        eval_data_config: DataConfig | None = None,
        tokenizer: KairosTokenizer | None = None,
    ):
        self.model_config = model_config
        self.data_config = data_config
        self.eval_data_config = eval_data_config
        self.train_config = train_config
        self.tokenizer = tokenizer or KairosTokenizer()
        # build() empties data_config in place, so snapshot pre-build configs for a DDP-launched job.
        self._ddp_snapshot = (
            copy.deepcopy(model_config),
            copy.deepcopy(data_config),
            copy.deepcopy(eval_data_config),
            copy.deepcopy(train_config),
        )

        # distributed (DDP) state; init_distributed()/build() fill these from torchrun env.
        self.distributed = False
        self.world_size = 1
        self.rank = 0
        self.local_rank = 0
        self.compiled = False  # build() sets this once torch.compile is (or isn't) applied

        self.device = train_config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"train_config.device={self.device!r} but no CUDA device is available")

        self.model: KairosDiffusionFM | None = None
        self.dataset: KairosPretrainingDataset | None = None
        self.loader: DataLoader | None = None
        self.eval_loader: DataLoader | None = None
        self.eval_dataset = None
        self.metrics = MetricsLog(None)  # replaced by a file log in train(); see kairos/metrics.py
        self._probe_loader_cache: DataLoader | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
        self.hf_trainer: KairosDiffusionTrainer | None = None
        self.writer: SummaryWriter | None = None

        # AMP: bf16 only on real tensor cores (Ampere+ CUDA, or any ROCm bf16-capable GPU)
        if torch.cuda.is_available():
            self.amp_device_type = "cuda"
            self.amp_dtype = _resolve_amp_dtype(train_config.amp_dtype, _bf16_hardware_available())
        elif torch.backends.mps.is_available():
            self.amp_device_type = "mps"
            self.amp_dtype = torch.float16
        else:
            self.amp_device_type = "cpu"
            self.amp_dtype = torch.float16
        self.use_amp = torch.cuda.is_available()
        self.scaler = torch.amp.GradScaler(
            "cuda" if self.use_amp else "cpu", enabled=self.use_amp and self.amp_dtype == torch.float16
        )

        self.log_rows: list[dict] = []
        self.eval_log_rows: list[dict] = []
        self.best_loss: float = float("inf")
        self.best_eval_loss: float = float("inf")
        # stage-independent best-criterion: plain CE (linear path, no reweight), comparable across curriculum stages.
        # Candidates are gated to the diffusion stage (_diffusion_start): an early MAE-phase low is never selected.
        self.best_plain_ce: float = float("inf")
        self._diffusion_start: int | None = None
        self._current_epoch: int = 1
        self.global_step: int = 0
        self.stability = NonFinitePolicy(train_config.max_consecutive_nan)
        self.curriculum_bounds: tuple[int, int] | None = None  # (mae_steps, transition_steps), set below
        self._cursor: tuple[int, float] = (
            0,
            0.0,
        )  # (batches consumed, summed loss) of the running epoch, saved with each checkpoint
        self._resume: dict | None = None  # position and RNG of the checkpoint a run resumes from
        self._tokens_seen = 0  # tokens of the optimizer steps taken in this process, for the metrics log

        # background disk writes for the frequent resumable checkpoint; see _save()/_flush_checkpoint_writes()
        self._ckpt_executor = ThreadPoolExecutor(max_workers=1)
        self._pending_ckpt_futures: list[Future] = []

    @classmethod
    def from_configs(cls, model_config, data_config, train_config, eval_data_config=None, tokenizer=None):
        """Constructs the pipeline from configs and builds it once: the shared entry point."""
        pipe = cls(model_config, data_config, train_config, eval_data_config, tokenizer)
        pipe.build()
        return pipe

    @property
    def is_main_process(self) -> bool:
        """True on rank 0 (or single process): logging / checkpoint / hub work is gated on this."""
        return not self.distributed or self.rank == 0

    @property
    def _forward_model(self):
        """Rank-0 diagnostic forward uses the raw model; DDP wrapper needs all ranks in sync."""
        return self.model if self.distributed else self.model_forward

    def _autocast(self):
        return torch.autocast(device_type=self.amp_device_type, dtype=self.amp_dtype, enabled=self.use_amp)

    @property
    def _num_workers(self) -> int:
        if self.data_config.num_workers is not None:
            return self.data_config.num_workers
        if self.data_config.batch_size <= 1:
            return 0
        # cap at available CPUs; a flat "8" can stall/hang on a 1-2 core machine.
        cpu_count = os.cpu_count() or 1
        return max(0, min(8, cpu_count - 1))

    # ------------------------------------------------------------------ build
    def _build_dataset(self, data_config: DataConfig | None = None) -> KairosPretrainingDataset:
        dc = data_config or self.data_config
        # cache the tokenized dataset on dc: a rebuild reuses it (correct + faster)
        cached = getattr(dc, "_cached_dataset", None)
        if cached is not None:
            return cached

        text_ex = dc.text_examples or []
        multi_ex = dc.multimodal_examples or []
        # chain instead of list+list: avoids a second full-length copy just to iterate it once
        examples = list(itertools.chain(text_ex, multi_ex)) if text_ex or multi_ex else []
        if examples:
            ds = KairosPretrainingDataset(
                multimodal_examples=examples,
                tokenizer=self.tokenizer,
                max_len=dc.max_len,
                stride=dc.stride,
                pack=dc.pack,
                modality_scale_factors=dc.modality_scale_factors,
            )
        elif dc.multimodal_path:
            ds = KairosPretrainingDataset(
                multimodal_path=dc.multimodal_path,
                tokenizer=self.tokenizer,
                max_len=dc.max_len,
                stride=dc.stride,
                pack=dc.pack,
                modality_scale_factors=dc.modality_scale_factors,
            )
        else:
            raise ValueError("DataConfig needs multimodal_examples, text_examples, and/or multimodal_path")

        # free the raw examples now that the dataset is tokenized; stash counts for reporting
        dc._text_examples_count = len(text_ex) or None
        dc._multimodal_examples_count = len(multi_ex) or None
        dc.text_examples = None
        dc.multimodal_examples = None
        dc._cached_dataset = ds
        del examples, text_ex, multi_ex
        return ds

    def build(self) -> KairosMultimodalPipeline:
        """Wires up dataset, model, optimizer, scheduler, and (if resuming later) the checkpoint."""
        dc, tc = self.data_config, self.train_config
        _seed_everything(
            tc.seed
        )  # the dataset, the initial weights and the masks are the same at every launch of a run

        self.distributed = init_distributed()
        if torch.cuda.is_available():
            # TF32 matmul: free precision/perf trade on Ampere+ for the fp32 ops autocast leaves untouched.
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        if self.distributed:
            self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
            self.rank = int(os.environ.get("RANK", "0"))
            self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            if torch.cuda.is_available():
                # share GPUs when there are more ranks than devices; DDP still syncs every rank
                self.gpu_index = self.local_rank % max(torch.cuda.device_count(), 1)
                torch.cuda.set_device(self.gpu_index)
                self.device = f"cuda:{self.gpu_index}"
            if not dist.is_initialized():
                raise RuntimeError("distributed env present but process group failed to initialize")

        self.dataset = self._build_dataset()
        num_workers = self._num_workers
        if self.distributed:
            train_sampler = DistributedSampler(
                self.dataset, num_replicas=self.world_size, rank=self.rank, shuffle=dc.shuffle, seed=dc.seed
            )
        else:
            train_sampler = _SeededSampler(len(self.dataset), dc.seed, dc.shuffle)
        self._train_sampler = train_sampler
        self.loader = DataLoader(
            self.dataset,
            batch_size=dc.batch_size,
            shuffle=False,
            sampler=train_sampler,
            drop_last=dc.drop_last,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=num_workers > 0,
            prefetch_factor=2 if num_workers > 0 else None,
        )

        if self.eval_data_config is not None:
            eval_dataset = self._build_dataset(self.eval_data_config)
            self.eval_dataset = eval_dataset
            eval_sampler = None
            if self.distributed:
                eval_sampler = DistributedSampler(
                    eval_dataset, num_replicas=self.world_size, rank=self.rank, shuffle=False
                )
            self.eval_loader = DataLoader(
                eval_dataset,
                batch_size=self.eval_data_config.batch_size,
                shuffle=False,
                sampler=eval_sampler,
                drop_last=False,
            )

        self.model = KairosDiffusionFM(
            self.model_config, vocab_size=len(self.tokenizer), num_octet_families=self.tokenizer.NUM_OCTET_FAMILIES
        ).to(self.device)
        # state_dict/generate keep using self.model; self.model_forward is the parallel wrapper.
        should_compile = tc.compile_model and _compile_backend_available()
        self.compiled = should_compile
        if should_compile:
            # avoid a graph break on gather_active's data-dependent max_len().item()
            torch._dynamo.config.capture_scalar_outputs = True
            # headroom for all 12 length buckets (+ grad_mode) to stabilize without eager fallback
            torch._dynamo.config.recompile_limit = 32
            # keeps autotuning in-process (no subprocess pool) so our tqdm relay can see it
            torch._inductor.config.compile_threads = 1
        if self.distributed:
            # Conditional forward (unused params) -> DDP needs find_unused_parameters.
            forward_module = torch.compile(self.model) if should_compile else self.model
            self.model_forward = DDP(
                forward_module,
                device_ids=[self.gpu_index] if torch.cuda.is_available() else None,
                find_unused_parameters=True,
            )
        else:
            if torch.cuda.device_count() > 1:
                warnings.warn(
                    "Multiple GPUs visible but not launched via torchrun: model_forward will only "
                    "use cuda:0. train() still auto-launches DDP across all visible GPUs; launch "
                    "the whole script via torchrun to use every GPU for summary/generate/evaluate "
                    "too.",
                    stacklevel=2,
                )
            self.model_forward = torch.compile(self.model) if should_compile else self.model
        # separate compiled instance: keeps eval's no_grad() from forcing train's graph to recompile
        self.eval_forward = torch.compile(self.model) if should_compile else self.model_forward
        self.optimizer = make_optimizer(self.model, tc.optimizer, tc.lr, tc.weight_decay, tc.adam_betas)
        n_steps = max(1, tc.epochs * len(self.loader))
        self.scheduler = make_scheduler(self.optimizer, n_steps, tc.warmup_frac)

        run_dir = Path(tc.run_dir)
        self.ckpt_dir = run_dir / "checkpoints"
        self.tb_dir = run_dir / "tensorboard"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.tb_dir.mkdir(parents=True, exist_ok=True)
        if self.is_main_process:
            (run_dir / "training_config.json").write_text(json.dumps(self.run_config_dict(), indent=2))

        self.hf_trainer = KairosDiffusionTrainer(
            model=self.model, args=TrainingArguments(output_dir=str(run_dir), report_to=tc.report_to)
        )
        self.hf_trainer.mask_eps = tc.mask_eps
        self.hf_trainer.mask_p_max = tc.mask_p_max
        self.hf_trainer.mask_reweight = tc.mask_reweight
        self.hf_trainer.mask_path = tc.mask_path
        self.hf_trainer.mask_sampling = tc.mask_sampling
        self.hf_trainer.noise_kind = tc.noise_kind
        self.hf_trainer.mask_reweight_clip = tc.mask_reweight_clip
        self.hf_trainer.octet_loss_weight = tc.octet_loss_weight
        self.hf_trainer.self_conditioning_prob = tc.self_conditioning_prob
        self.hf_trainer.moe_aux_loss_weight = tc.moe_aux_loss_weight
        self.writer = SummaryWriter(str(self.tb_dir)) if self.is_main_process else None

        if tc.hub_repo_id and tc.hub_push_every_ckpt and self.is_main_process:
            from huggingface_hub import HfApi

            HfApi().create_repo(tc.hub_repo_id, private=tc.hub_private, exist_ok=True)
        return self

    # -------------------------------------------------------------- summary
    def summary(self, benchmark: bool = True, n_bench_steps: int = 5, ddp_benchmark: bool = False) -> TrainingSummary:
        """Report params/memory/time; benchmark=True uses one real step, not param formulas."""
        self._require_built()
        if ddp_benchmark and benchmark and not self.distributed and torch.cuda.device_count() > 1:
            kwargs = {"benchmark": True, "n_bench_steps": n_bench_steps}
            results = self._run_via_ddp("summary", resume=False, action_kwargs=kwargs)
            return results["summary"]
        if benchmark and not self.distributed and torch.cuda.device_count() > 1:
            warnings.warn(
                "Multiple GPUs visible: benchmark will only use cuda:0 (fast, single-process). "
                "Pass summary(ddp_benchmark=True) for a real multi-GPU torchrun benchmark -- slower "
                "to start (full pipeline rebuild per rank) and can hang in constrained notebook "
                "environments (Kaggle/Colab rendezvous issues).",
                stacklevel=2,
            )

        mem_report = None
        avg_step_time = None
        if benchmark and self.is_main_process:
            model_state = copy.deepcopy(self.model.state_dict())
            optimizer_state = copy.deepcopy(self.optimizer.state_dict())
            loader_iter = iter(self.loader)

            def step_fn():
                batch = next(loader_iter)
                batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
                self.optimizer.zero_grad()
                with self._autocast():
                    loss = self.hf_trainer.compute_loss(self._forward_model, batch)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.train_config.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()

            try:
                # memory: uncompiled self.model only, isolated from any compiled timing below.
                batch = next(loader_iter)
                batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

                def loss_fn():
                    return self.hf_trainer.compute_loss(self.model, batch)

                with relay_autotune_output("memory measurement"):
                    mem_report = detailed_memory_report(
                        self.model,
                        self.optimizer,
                        loss_fn,
                        self.device,
                        autocast_ctx=self._autocast,
                        scaler=self.scaler,
                    )

                # generous warmup so varied bucket sizes/grad_mode stabilize before timing
                warmup = max(2 * n_bench_steps, 10) if self.compiled else 0
                avg_step_time = benchmark_step_time(step_fn, n_steps=n_bench_steps, warmup=warmup)
            except StopIteration:
                pass
            finally:
                self.model.load_state_dict(model_state)
                self.optimizer.load_state_dict(optimizer_state)
                del model_state, optimizer_state
                self._release_transient_memory()

        ts = training_summary(
            self.model,
            self.loader,
            epochs=self.train_config.epochs,
            step_fn=None,
            n_bench_steps=n_bench_steps,
            num_experts_per_tok=self.model_config.num_experts_per_tok if self.model_config.use_moe else None,
            num_local_experts=self.model_config.num_local_experts if self.model_config.use_moe else None,
        )
        # here only for the benchmark=False static estimate; benchmark=True routes via DDP above.
        n_gpus = torch.cuda.device_count() if not self.distributed and torch.cuda.device_count() > 1 else 1
        ts.n_gpus = n_gpus
        ts.single_gpu_benchmark = benchmark and n_gpus > 1 and not self.distributed
        ts.attn_impl = _ATTN_IMPL
        ts.delta_rule_backend = _DELTA_RULE_BACKEND
        ts.causal_conv1d_backend = _CAUSAL_CONV1D_BACKEND
        if n_gpus > 1:
            ts.steps_per_epoch = math.ceil(ts.steps_per_epoch / n_gpus)
            ts.total_steps = ts.epochs * ts.steps_per_epoch
        if avg_step_time is not None:
            ts.avg_step_time_sec = avg_step_time
            ts.estimated_total_time_sec = avg_step_time * ts.total_steps
        if mem_report is not None:
            ts.param_memory_mb = mem_report.unique_param_bytes / 1e6
            ts.optimizer_memory_mb = mem_report.optimizer_state_bytes / 1e6
            ts.total_memory_mb = mem_report.rss_after_optimizer_step_mb - mem_report.rss_before_mb
            ts.measured_memory = True
        return ts

    # ------------------------------------------------------------ memory report
    def memory_report(self) -> DetailedMemoryReport:
        """Real measured memory for one train step; runs it then restores model/optimizer state."""
        self._require_built()
        if not self.is_main_process:
            return None
        model_state = copy.deepcopy(self.model.state_dict())
        optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        loader_iter = iter(self.loader)
        batch = next(loader_iter)
        batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

        def loss_fn():
            # hooks mutate a closure var every layer; torch.compile would recompile on each change.
            return self.hf_trainer.compute_loss(self.model, batch)

        try:
            return detailed_memory_report(
                self.model,
                self.optimizer,
                loss_fn,
                self.device,
                autocast_ctx=self._autocast,
                scaler=self.scaler,
            )
        finally:
            self.model.load_state_dict(model_state)
            self.optimizer.load_state_dict(optimizer_state)
            del model_state, optimizer_state
            self._release_transient_memory()

    # ------------------------------------------------------------ time profile
    def profile(self, n_steps: int = 3) -> ModuleTimeReport:
        """Per-module wall-clock time (fwd+bwd), avg over n_steps; restores state after."""
        self._require_built()
        if not self.is_main_process:
            return None
        model_state = copy.deepcopy(self.model.state_dict())
        optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        loader_iter = iter(self.loader)
        batch = next(loader_iter)
        batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

        def step_fn():
            self.optimizer.zero_grad()
            with self._autocast():
                loss = self.hf_trainer.compute_loss(self._forward_model, batch)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.train_config.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

        try:
            return profile_module_time(self.model, step_fn, self.device, n_steps=n_steps)
        finally:
            self.model.load_state_dict(model_state)
            self.optimizer.load_state_dict(optimizer_state)
            del model_state, optimizer_state
            self._release_transient_memory()

    def data_report(self, sample_size: int = 200, split: str = "train"):
        """Raw-vs-tokenized per-modality stats; falls back to the built dataset if freed."""
        if split not in ("train", "eval"):
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        dc = self.data_config if split == "train" else self.eval_data_config
        loader = self.loader if split == "train" else self.eval_loader
        if dc is None:
            raise RuntimeError(f"data_report(split={split!r}) needs an eval_data_config on this pipeline")

        examples = dc.multimodal_examples
        if examples is None and dc.multimodal_path:
            examples = torch.load(dc.multimodal_path, weights_only=False)
        try:
            if examples:
                return diagnose_multimodal_examples(
                    examples,
                    tokenizer=self.tokenizer,
                    modality_scale_factors=dc.modality_scale_factors,
                    max_len=dc.max_len,
                    sample_size=sample_size,
                )
            if loader is not None and getattr(loader.dataset, "ds", None) is not None:
                return diagnose_built_dataset(loader.dataset.ds, sample_size=sample_size)
            raise RuntimeError(
                f"data_report(split={split!r}) needs multimodal_examples/multimodal_path, or a built pipeline"
            )
        finally:
            self._release_transient_memory()

    def control_alternation_report(self, sample_size: int = 200, split: str = "train"):
        """Decodes each sampled row's CONTROL segments; surfaces rows truncated mid-byte by a window cut (see dataset module)."""
        if split not in ("train", "eval"):
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        loader = self.loader if split == "train" else self.eval_loader
        if loader is None or getattr(loader.dataset, "ds", None) is None:
            raise RuntimeError(f"control_alternation_report(split={split!r}) needs a built pipeline")
        return diagnose_control_alternation(loader.dataset.ds, self.tokenizer, sample_size=sample_size)

    def plot_row(self, row: int = 0, split: str = "train", max_segments: int | None = None) -> None:
        """Reconstructs and plots row `row` of the built (tokenized) dataset in document order."""
        if split not in ("train", "eval"):
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        loader = self.loader if split == "train" else self.eval_loader
        if loader is None or getattr(loader.dataset, "ds", None) is None:
            raise RuntimeError(f"plot_row(split={split!r}) needs a built pipeline")
        input_ids = loader.dataset.ds.with_format("torch")[row]["input_ids"]
        plot_tokenized_row(self.tokenizer, input_ids, max_segments=max_segments)

    def show(
        self,
        n: int = 3,
        modality: str | None = None,
        split: str = "train",
        seed: int = 0,
        max_segments: int | None = None,
    ) -> None:
        """Plots n real tokenized rows; modality=None: n random, else only rows containing it."""
        if split not in ("train", "eval"):
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        loader = self.loader if split == "train" else self.eval_loader
        if loader is None or getattr(loader.dataset, "ds", None) is None:
            raise RuntimeError(f"show(split={split!r}) needs a built pipeline")
        built = loader.dataset.ds

        if modality is None:
            total = len(built)
            rows = random.Random(seed).sample(range(total), min(n, total)) if total else []
        else:
            rows = find_rows_with_modality(built, modality, n=n, seed=seed)
            if not rows:
                print(f"no rows with modality={modality!r} found in this sample")
                return

        for row in rows:
            print(f"--- row {row} ---")
            self.plot_row(row=row, split=split, max_segments=max_segments)

    def preview_tokenized(
        self, n: int = 1, modality: str | None = None, split: str = "train", sample_size: int = 200, seed: int = 0
    ) -> None:
        """Tokenized pipe.show(): overlays CONTROL state/action; n rows/modality by default."""
        if split not in ("train", "eval"):
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        loader = self.loader if split == "train" else self.eval_loader
        if loader is None or getattr(loader.dataset, "ds", None) is None:
            raise RuntimeError(f"preview_tokenized(split={split!r}) needs a built pipeline")
        preview_tokenized_examples(
            self.tokenizer, loader.dataset.ds, n=n, modality=modality, sample_size=sample_size, seed=seed
        )

    def inspect_batch_df(self, n: int = 1, from_loader: bool = True):
        """inspect_batch(), pre-flattened into a pandas DataFrame ready to print."""
        import pandas as pd

        reports = self.inspect_batch(n=n, from_loader=from_loader)
        return pd.DataFrame(
            [
                {
                    "row": r["row"],
                    "modality_counts": r["modality_counts"],
                    "token_id_range": r["token_id_range"],
                    "top_token_ids": r["top_token_ids"],
                    "max_repeat_run": r["max_repeat_run"],
                    "out_of_bounds_tokens": len(r["out_of_bounds"]["token_ids"]),
                    "out_of_bounds_modality": len(r["out_of_bounds"]["modality_ids"]),
                    "pad_frac": round(r["pad_frac"], 3) if r["pad_frac"] is not None else None,
                }
                for r in reports
            ]
        )

    @staticmethod
    def _release_transient_memory() -> None:
        """gc.collect() + malloc_trim(0): return freed deepcopy pages to the OS; no-op off glibc."""
        import gc

        gc.collect()
        try:
            import ctypes

            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass

    # ---------------------------------------------------------------- eval
    def evaluate(self, step: int | None = None) -> dict | None:
        """Loss on the held-out eval set, capped at eval_batches; logs to tensorboard."""
        if self.eval_loader is None:
            return None
        step = self.global_step if step is None else step
        tc = self.train_config
        losses: list[float] = []
        seen = 0
        self.model.eval()
        try:
            with torch.no_grad():
                for batch in self.eval_loader:
                    batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
                    with self._autocast():
                        losses.append(self.hf_trainer.compute_loss(self.eval_forward, batch).item())
                    seen += 1
                    if tc.eval_batches and seen >= tc.eval_batches:
                        break
        finally:
            self.model.train()
        if not losses:
            return None

        local_sum = sum(losses)
        local_count = len(losses)
        if self.distributed:
            stats = torch.tensor([local_sum, local_count], device=self.device, dtype=torch.float)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            local_sum, local_count = float(stats[0]), int(stats[1])
        eval_loss = local_sum / max(1, local_count)

        if not self.is_main_process:
            return None
        self.best_eval_loss = min(self.best_eval_loss, eval_loss)
        row = {"step": step, "loss": eval_loss, "batches": local_count}
        self.eval_log_rows.append(row)
        self.writer.add_scalar("eval/loss", eval_loss, step)
        self._log_eval_metrics(step, row)
        return row

    def _probe_loader(self) -> DataLoader:
        """A fixed random subset of the training windows, in its own loader so it never disturbs the training iterator."""
        if self._probe_loader_cache is None:
            n = min(len(self.dataset), self.train_config.plain_ce_batches * self.data_config.batch_size)
            order = torch.randperm(len(self.dataset), generator=torch.Generator().manual_seed(0))[:n].tolist()
            self._probe_loader_cache = DataLoader(
                torch.utils.data.Subset(self.dataset, order), batch_size=self.data_config.batch_size, shuffle=False
            )
        return self._probe_loader_cache

    def _log_eval_metrics(self, step: int, row: dict) -> None:
        record = {"step": step, "eval_loss": row["loss"], "eval_batches": row["batches"]}
        n = self.train_config.plain_ce_batches
        if n > 0:
            record["plain_ce"] = {
                "train": plain_ce_by_modality(self, self._probe_loader(), n),
                "heldout": plain_ce_by_modality(self, self.eval_loader, n),
            }
            # best.pt picks the lowest plain CE among evaluations in the diffusion stage: held-out first
            # (generalization), training windows as fallback — both stay comparable when the curriculum switches stages,
            # unlike raw loss; earlier MAE/transition evaluations never take the slot (see `in_diffusion` below)
            criterion = record["plain_ce"]["heldout"].get("all")
            if criterion is None:
                criterion = record["plain_ce"]["train"].get("all")
            # only diffusion-stage weights are valid best.pt candidates: the MAE/transition losses run on a different
            # objective, so their (lower) plain CE must not win the slot — until that stage actually starts, nothing moves
            in_diffusion = self._diffusion_start is None or step >= self._diffusion_start
            if in_diffusion and isinstance(criterion, (int, float)) and criterion < self.best_plain_ce:
                self.best_plain_ce = float(criterion)
                self._save(self.ckpt_dir / "best.pt", criterion, self._current_epoch, wait=False)
                tc = self.train_config
                if tc.hub_repo_id and tc.hub_push_every_ckpt:
                    self._flush_checkpoint_writes()  # an in-flight last.pt write must not race the best rewrite
                    self._push_checkpoint_to_hub(self.ckpt_dir / "best.pt")
        if torch.cuda.is_available():
            record["gpu_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
        self.metrics.event("eval", **record)

    def _log_start(self, start_epoch: int, resumed: bool, total_steps: int) -> None:
        """First record of every launch: where it starts, what it trains on, and (fresh runs) the unigram floors."""
        tc = self.train_config
        record = {
            "resumed": resumed,
            "step": self.global_step,
            "epoch": start_epoch,
            "total_steps": total_steps,
            "steps_per_epoch": len(self.loader),
            "windows": len(self.dataset),
            "eval_windows": len(self.eval_dataset) if self.eval_dataset is not None else 0,
            "batch_size": self.data_config.batch_size,
            "max_len": self.data_config.max_len,
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "train_config": asdict(tc),
        }
        if not resumed and tc.plain_ce_batches > 0 and self.eval_dataset is not None:
            record["unigram_floors"] = unigram_floors(
                self.dataset, self.eval_dataset, len(self.tokenizer), tc.floor_windows
            )
        self.metrics.event("start", **record)

    @property
    def nan_log(self) -> list[dict]:
        """Every batch dropped for a non-finite loss or cache so far, with its diagnostics."""
        return self.stability.log

    @property
    def skipped_nonfinite_steps(self) -> int:
        """Number of batches this process has dropped because they produced non-finite losses."""
        return self.stability.skips

    # ---------------------------------------------------------- overfit test
    def _optimizer_step(
        self, loss: torch.Tensor, optimizer: torch.optim.Optimizer, scheduler, sync_ranks: bool = False
    ) -> bool:
        """AMP backward + grad clip + optimizer/scheduler step; returns False if grads were non-finite."""

        def moe_bias_tick():
            if self.model_config.use_moe and self.train_config.moe_bias_update_rate:
                update_moe_bias(self.model, self.train_config.moe_bias_update_rate)

        applied = optimizer_step(
            loss,
            scaler=self.scaler,
            optimizer=optimizer,
            scheduler=scheduler,
            parameters=self.model.parameters(),
            grad_clip=self.train_config.grad_clip,
            on_update=moe_bias_tick,
        )
        # with DDP the grad sync already spreads NaN across ranks; this consensus still guards
        # any locally-computed decision (e.g. a clip norm from an unsynced parameter)
        return step_consensus(applied, self.device) if sync_ranks and self.distributed else applied

    def overfit_test(
        self,
        n_examples: int = 64,
        steps: int = 200,
        lr: float = 1e-3,
        seed: int = 0,
        progress_callback=None,
        mask_p_max: float | None = None,
        mask_reweight: bool | None = None,
        log_every: int = 0,
        freeze_callback=None,
        heldout: int = 0,
        checkpoint: str | Path | None = None,
        checkpoint_every: int = 50,
        after_training=None,
    ) -> list[dict]:
        """Trains on a tiny subset to check memorization, walking the active curriculum stages."""
        self._require_built()
        if not self.is_main_process:
            return []
        from torch.utils.data import Subset

        saved_model = copy.deepcopy(self.model.state_dict())
        saved_opt = copy.deepcopy(self.optimizer.state_dict()) if self.optimizer is not None else None
        saved_sch = copy.deepcopy(self.scheduler.state_dict()) if self.scheduler is not None else None
        saved_loader = self.loader
        saved_step = self.global_step
        saved_logs = self.log_rows
        saved_best = self.best_loss
        saved_eval_logs = self.eval_log_rows
        saved_best_eval = self.best_eval_loss
        saved_mask_p_max = self.hf_trainer.mask_p_max
        saved_mask_reweight = self.hf_trainer.mask_reweight

        # the seed drives step order, masking noise and the sampling metrics, not only the subset
        torch.manual_seed(seed)
        tc = self.train_config
        if mask_p_max is not None or mask_reweight is not None:
            # single fixed regime for the whole call, explicitly requested
            fixed_p_max = mask_p_max if mask_p_max is not None else saved_mask_p_max
            fixed_reweight = mask_reweight if mask_reweight is not None else saved_mask_reweight
            self.curriculum_bounds = None

            def stage_at(_step: int) -> tuple[float, float]:
                return fixed_p_max, float(fixed_reweight)
        else:
            # same curriculum as train(), proportionally compressed into `steps` total steps
            mae_steps = round(steps * tc.mae_epochs / tc.epochs)
            transition_steps = round(steps * tc.transition_epochs / tc.epochs)
            self.curriculum_bounds = (mae_steps, transition_steps)

            def stage_at(_step: int) -> tuple[float, float]:
                return stage_mask_schedule(
                    _step,
                    mae_steps,
                    transition_steps,
                    tc.mask_mae_p_max,
                    tc.mask_mae_reweight,
                    tc.mask_p_max,
                    tc.mask_reweight,
                )

        n = min(n_examples, len(self.dataset))
        if n == 0 or steps <= 0:
            raise ValueError("overfit_test needs a non-empty dataset and steps > 0")
        indices = random.Random(seed).sample(range(len(self.dataset)), n)
        loader = DataLoader(
            Subset(self.dataset, indices),
            batch_size=self.data_config.batch_size,
            shuffle=True,
        )
        opt = make_optimizer(self.model, tc.optimizer, lr, tc.weight_decay, tc.adam_betas)
        sch = make_scheduler(opt, max(1, steps), tc.warmup_frac)
        self.log_rows = []
        self.eval_log_rows = []
        self.best_loss = float("inf")
        self.best_eval_loss = float("inf")

        logs: list[dict] = []
        try:
            self.model.train()
            # resume: the loader is rebuilt from the RNG state of its epoch, then fast-forwarded
            checkpoint = Path(checkpoint) if checkpoint else None
            state = (
                torch.load(checkpoint, map_location="cpu", weights_only=False)
                if checkpoint and checkpoint.exists()
                else None
            )
            if state:
                self.model.load_state_dict(state["model"])
                opt.load_state_dict(state["optimizer"])
                sch.load_state_dict(state["scheduler"])
                logs = state["logs"]
                self.global_step += len(logs)
                torch.set_rng_state(state["epoch_rng"])
            epoch_rng, used = torch.get_rng_state(), 0
            it = iter(loader)
            if state:
                for used in range(1, state["used"] + 1):
                    next(it)
                torch.set_rng_state(state["rng"])
            for step in range(len(logs), steps):
                if freeze_callback is not None:
                    freeze_callback(step)
                try:
                    batch = next(it)
                except StopIteration:
                    epoch_rng, used = torch.get_rng_state(), 0
                    it = iter(loader)
                    batch = next(it)
                used += 1
                batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

                opt.zero_grad()
                self.hf_trainer.mask_p_max, self.hf_trainer.mask_reweight = stage_at(step)
                with self._autocast():
                    loss = self.hf_trainer.compute_loss(self._forward_model, batch)
                loss_val = loss.item()
                if not math.isfinite(loss_val):
                    warnings.warn(
                        f"overfit_test hit a non-finite loss at step {step} - the model cannot memorize "
                        f"this data (diagnostics: {getattr(self.hf_trainer, 'last_loss_diagnostics', None)})",
                        stacklevel=2,
                    )
                    break
                self._optimizer_step(loss, opt, sch)

                self.global_step += 1
                logs.append({"step": step, "loss": loss_val})
                if log_every and (step % log_every == 0 or step == steps - 1):
                    print(f"  step {step + 1}/{steps}  loss={loss_val:.4f}")
                if progress_callback is not None:
                    progress_callback(self.global_step, steps, loss_val)
                if checkpoint and (step + 1) % checkpoint_every == 0 and step + 1 < steps:
                    checkpoint.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "model": self.model.state_dict(),
                            "optimizer": opt.state_dict(),
                            "scheduler": sch.state_dict(),
                            "logs": logs,
                            "epoch_rng": epoch_rng,
                            "used": used,
                            "rng": torch.get_rng_state(),
                        },
                        checkpoint.with_suffix(".tmp"),
                    )
                    checkpoint.with_suffix(".tmp").replace(checkpoint)

            if checkpoint:
                checkpoint.unlink(missing_ok=True)
            if after_training is not None:
                after_training(logs)  # the trained weights are restored when this method returns
            self.overfit_reference_loss = self._reference_loss(loader)
            self.overfit_sampling_accuracy = self._sampling_accuracy(loader)
            self.overfit_heldout_loss = None
            rest = sorted(set(range(len(self.dataset))) - set(indices))
            if heldout > 0 and rest:
                picked = random.Random(seed + 1).sample(rest, min(heldout, len(rest)))
                held = DataLoader(Subset(self.dataset, picked), batch_size=self.data_config.batch_size, shuffle=True)
                self.overfit_heldout_loss = self._reference_loss(held)
            first, last = logs[0]["loss"], logs[-1]["loss"]
            tail = sum(r["loss"] for r in logs[-max(1, len(logs) // 10) :]) / max(1, len(logs) // 10)
            print(f"overfit_test: {len(logs)} steps on {n} examples - loss {first:.4f} -> {tail:.4f} (last {last:.4f})")
            print(f"overfit_test: reference CE (linear, p_max=1, no reweight) {self.overfit_reference_loss:.4f}")
            print(f"overfit_test: sampling accuracy {self.overfit_sampling_accuracy}")
            if self.overfit_heldout_loss is not None:
                print(f"overfit_test: held-out reference CE {self.overfit_heldout_loss:.4f}")
            return logs
        finally:
            self.model.load_state_dict(saved_model)
            if saved_opt is not None:
                self.optimizer.load_state_dict(saved_opt)
            if saved_sch is not None:
                self.scheduler.load_state_dict(saved_sch)
            self.loader = saved_loader
            self.global_step = saved_step
            self.log_rows = saved_logs
            self.best_loss = saved_best
            self.eval_log_rows = saved_eval_logs
            self.best_eval_loss = saved_best_eval
            self.hf_trainer.mask_p_max = saved_mask_p_max
            self.hf_trainer.mask_reweight = saved_mask_reweight

    def _reference_loss(self, loader, n_batches: int = 20) -> float:
        # common yardstick across regimes: plain CE, linear path, p ~ U(0, 1), never the training regime
        trainer = self.hf_trainer
        saved = (trainer.mask_path, trainer.mask_p_max, trainer.mask_reweight, trainer.mask_sampling)
        trainer.mask_path, trainer.mask_p_max, trainer.mask_reweight = "linear", 1.0, False
        trainer.mask_sampling = "uniform"
        losses = []
        try:
            with torch.no_grad():
                for _ in range(n_batches):
                    batch = next(iter(loader))
                    batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
                    with self._autocast():
                        losses.append(trainer.compute_loss(self._forward_model, batch).item())
        finally:
            trainer.mask_path, trainer.mask_p_max, trainer.mask_reweight, trainer.mask_sampling = saved
        return sum(losses) / len(losses)

    def _sampling_accuracy(self, loader, steps=(8, 16)) -> dict[str, float]:
        # exact-token rate of continuations of memorized rows: DFM Euler sampler vs the entropy-bound generate()
        batch = {k: v.to(self.device) for k, v in next(iter(loader)).items()}
        ids, modality = batch["input_ids"], batch.get("modality_ids")
        prompt = min(32, ids.size(1) // 2)
        new = min(64, ids.size(1) - prompt, self.model.config.canvas_length)
        target = ids[:, prompt : prompt + new]
        vocab, result = self.model.lm_head.vocab_size, {}
        self.model.eval()
        try:
            with torch.no_grad(), self._autocast():
                for n_steps in steps:
                    x = ids[:, : prompt + new].clone()
                    x[:, prompt:] = torch.randint(0, vocab, x[:, prompt:].shape, device=x.device)
                    for i in range(n_steps):
                        mod = None if modality is None else modality[:, : x.size(1)]
                        logits = self.model(decoder_input_ids=x, modality_ids=mod).logits[:, prompt:]
                        x[:, prompt:] = dfm_euler_step(
                            x[:, prompt:], logits, i / n_steps, 1.0 / n_steps, self.hf_trainer.mask_path
                        )
                    result[f"dfm_{n_steps}"] = (x[:, prompt:] == target).float().mean().item()
                    generated = [
                        self.generate(row[:prompt].tolist(), max_new_tokens=new, max_denoising_steps=n_steps, seed=0)
                        for row in ids
                    ]
                    hits = [
                        torch.tensor(g[prompt : prompt + new], device=ids.device) == target[r]
                        for r, g in enumerate(generated)
                    ]
                    result[f"gen_{n_steps}"] = torch.stack(hits).float().mean().item()
        finally:
            self.model.train()
        return result

    # ---------------------------------------------------------------- train
    def _require_built(self):
        if self.model is None:
            raise RuntimeError("call .build() before .train()/.evaluate()/.check_per_modality_loss()")

    def train(
        self,
        progress_callback=None,
        resume: bool = True,
        memory_bank: KairosMultiCache | None = None,
        ddp_launch: bool | None = None,
        n_proc: int | None = None,
        phase_callback=None,
    ) -> list[dict]:
        """Runs the training loop; resumes from local last.pt or the hub if unavailable."""
        self._require_built()
        # single process, several GPUs visible -> spawn a torchrun job (one GPU per rank).
        auto_launch = ddp_launch is None and not self.distributed and torch.cuda.device_count() > 1
        if auto_launch or ddp_launch:
            results = self._run_via_ddp(
                "train",
                n_proc=n_proc,
                progress_callback=progress_callback,
                phase_callback=phase_callback,
                resume=resume,
            )
            for key, value in results.items():
                setattr(self, key, value)
            return self.log_rows
        tc = self.train_config
        if len(self.loader) == 0:
            raise ValueError(
                f"no training batch: {len(self.dataset)} window(s) < batch_size={self.data_config.batch_size} "
                "with drop_last=True; add data, lower batch_size or set drop_last=False"
            )
        self.model.train()

        last_ckpt = self.ckpt_dir / "last.pt"
        start_epoch = 1
        if resume:
            if self.distributed:
                # rank0 materializes last.pt (local or hub); all ranks then load the same file.
                if self.is_main_process and not last_ckpt.exists() and tc.hub_repo_id:
                    ckpt = self._try_resume_from_hub(tc.hub_repo_id)
                    if ckpt is not None:
                        torch.save(ckpt, last_ckpt)
                dist.barrier()
                if last_ckpt.exists():
                    start_epoch = self._safe_resume(last_ckpt)
            else:
                if last_ckpt.exists():
                    start_epoch = self._safe_resume(last_ckpt)
                elif tc.hub_repo_id:
                    ckpt = self._try_resume_from_hub(tc.hub_repo_id)
                    if ckpt is not None:
                        start_epoch = self._adopt_resume(ckpt)

        total_steps = tc.epochs * len(self.loader)
        mae_steps = tc.mae_epochs * len(self.loader)
        transition_steps = tc.transition_epochs * len(self.loader)
        self.curriculum_bounds = (mae_steps, transition_steps)
        # first step at which the diffusion stage begins (same convention as trainer.stage_name_at); None when the run has no
        # diffusion stage at all, in which case best.pt falls back to ungated selection
        self._diffusion_start = None if tc.diffusion_epochs <= 0 else mae_steps + transition_steps
        # eval_every (steps) wins if set explicitly; else derive from eval_every_epochs
        if tc.eval_every > 0:
            eval_every_steps = tc.eval_every
        elif tc.eval_every_epochs:
            eval_every_steps = max(1, round(tc.eval_every_epochs * len(self.loader)))
        else:
            eval_every_steps = 0
        prev_cache = None
        use_memory_gate = getattr(self.model_config, "use_memory_gate", False)
        skip_baseline = self.stability.skips  # per-call count; the policy itself is process-wide
        self.stability.max_consecutive_nan = tc.max_consecutive_nan

        def _skip_nonfinite(loss_val, batch, cache_params, diag, cache_is_bad):
            nonlocal prev_cache
            entry = self.stability.record(
                self.global_step + 1,
                loss_val,
                batch,
                cache_params,
                diag,
                cache_nonfinite=use_memory_gate and cache_is_bad,
            )
            # never carry a poisoned recurrent state into the next batch
            prev_cache = None
            warn_skipped(self.global_step + 1, loss_val, entry)
            if progress_callback is not None:
                progress_callback(self.global_step, total_steps, loss_val)
            if self.stability.consecutive >= tc.max_consecutive_nan:
                raise RuntimeError(self.stability.stuck(self.global_step + 1, source=self.locate_nan_source()))

        if self.is_main_process:
            self.metrics = MetricsLog(self.ckpt_dir.parent / "metrics.jsonl")
            self._log_start(start_epoch, resumed=start_epoch > 1 or self.global_step > 0, total_steps=total_steps)
        started = time.time()
        stopped = finished = False
        loss_val = float("nan")

        if tc.eval_at_start and self.eval_loader is not None and self.global_step == 0:
            self.evaluate(step=self.global_step)

        try:
            for epoch in range(start_epoch, tc.epochs + 1):
                if self._train_sampler is not None:
                    self._train_sampler.set_epoch(epoch)  # reshuffle per epoch identically on all ranks
                self._current_epoch = epoch
                epoch_loss, skip = 0.0, 0
                resume, self._resume = (self._resume, None) if epoch == start_epoch else (None, self._resume)
                at_epoch_start = resume is not None and resume["epoch_batch"] == 0
                if at_epoch_start and resume.get("rng") is not None:
                    _set_rng_state(resume["rng"])  # saved before the epoch's iterator drew its seed: restore first
                batches = iter(self.loader)
                if resume is not None and not at_epoch_start:
                    # same epoch order (seeded), batches already trained on skipped, random state as it was at the save
                    skip, epoch_loss = resume["epoch_batch"], resume["epoch_loss"]
                    batches = itertools.islice(batches, skip, None)
                    if resume.get("rng") is not None:
                        _set_rng_state(resume["rng"])
                batches_done = skip
                for batch in batches:
                    if tc.max_steps and self.global_step >= tc.max_steps:  # a relaunch with the same limit adds nothing
                        stopped = True
                        break
                    batches_done += 1
                    self._cursor = (batches_done, epoch_loss)
                    batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

                    cache_params = None
                    cache_nonfinite = False
                    if use_memory_gate:
                        cur_bsz = batch["input_ids"].size(0)
                        memory_caches = [c for c in (prev_cache, memory_bank) if c is not None]
                        if memory_caches:
                            cache_params = gate_memory_bank(self.model, memory_caches, cur_bsz)
                        else:
                            cache_params = KairosMultiCache(self.model_config)
                        cache_nonfinite = not cache_is_finite(cache_params)

                    self.optimizer.zero_grad()
                    # pure function of global_step: resuming mid-curriculum picks the right stage
                    self.hf_trainer.mask_p_max, self.hf_trainer.mask_reweight = stage_mask_schedule(
                        self.global_step,
                        mae_steps,
                        transition_steps,
                        tc.mask_mae_p_max,
                        tc.mask_mae_reweight,
                        tc.mask_p_max,
                        tc.mask_reweight,
                    )
                    with self._autocast():
                        loss = self.hf_trainer.compute_loss(self.model_forward, batch, cache_params=cache_params)
                    loss_val = loss.item()
                    if self.distributed:
                        # identical loss on every rank -> identical skip/abort decisions and logs
                        loss_reduced = loss.detach().clone()
                        dist.all_reduce(loss_reduced, op=dist.ReduceOp.SUM)
                        loss_val = float(loss_reduced / self.world_size)
                    diag = getattr(self.hf_trainer, "last_loss_diagnostics", None)
                    cache_after_nonfinite = use_memory_gate and not cache_is_finite(cache_params)
                    if not math.isfinite(loss_val) or cache_after_nonfinite:
                        _skip_nonfinite(loss_val, batch, cache_params, diag, cache_nonfinite or cache_after_nonfinite)
                        continue
                    self.stability.applied()  # a finite loss resets the consecutive-NaN counter
                    if use_memory_gate:
                        # commit a bounded, finite recurrent state only after the loss is known to be finite
                        sanitize_cache(cache_params)
                        prev_cache = cache_params

                    if not self._optimizer_step(loss, self.optimizer, self.scheduler, sync_ranks=True):
                        _skip_nonfinite(float("nan"), batch, cache_params, diag, False)
                        continue

                    epoch_loss += loss_val
                    self._cursor = (batches_done, epoch_loss)
                    self.global_step += 1

                    if self.is_main_process:
                        self.writer.add_scalar("train/loss", loss_val, self.global_step)
                        self.writer.add_scalar("train/lr", self.scheduler.get_last_lr()[0], self.global_step)
                        self.writer.add_scalar("train/mask_p_max", self.hf_trainer.mask_p_max, self.global_step)
                        self.writer.add_scalar("train/mask_reweight", self.hf_trainer.mask_reweight, self.global_step)
                        self.log_rows.append({"step": self.global_step, "epoch": epoch, "loss": loss_val})
                        self._tokens_seen += batch["input_ids"].numel()
                        self.metrics.step(
                            self.global_step,
                            epoch,
                            loss_val,
                            self.scheduler.get_last_lr()[0],
                            self._tokens_seen,
                            mask_p_max=self.hf_trainer.mask_p_max,
                        )

                        if progress_callback is not None:
                            progress_callback(self.global_step, total_steps, loss_val)

                    if eval_every_steps > 0 and self.global_step % eval_every_steps == 0:
                        eval_row = self.evaluate()  # all ranks join the all_reduce inside
                        if eval_row is not None:
                            print(
                                f"[eval @ step {eval_row['step']}] loss {eval_row['loss']:.4f} "
                                f"(best {self.best_eval_loss:.4f})"
                            )

                    if self.is_main_process:
                        # always the latest state, written at every step (async on a single worker, serialized): any crash is resumable
                        self._save(last_ckpt, loss_val, epoch, wait=False)  # overwritten
                        if self.global_step % tc.save_every == 0:
                            step_ckpt = self.ckpt_dir / f"step_{self.global_step:06d}.pt"
                            self._save(step_ckpt, loss_val, epoch)
                            if tc.hub_repo_id and tc.hub_push_every_ckpt:
                                self._flush_checkpoint_writes()  # last_ckpt may still be in-flight (async save)
                                self._push_checkpoint_to_hub(step_ckpt)
                                self._push_checkpoint_to_hub(last_ckpt)
                                self._push_metrics_to_hub()

                    if tc.max_steps and self.global_step >= tc.max_steps:
                        stopped = True
                        break

                if stopped:
                    break
                if self.is_main_process:
                    self._cursor = (0, 0.0)
                    self._save(
                        last_ckpt, loss_val, epoch + 1
                    )  # resumable at epoch boundaries: restarts at the next epoch

                    avg_loss = epoch_loss / max(1, len(self.loader))
                    self.writer.add_scalar("train/epoch_avg_loss", avg_loss, epoch)
                    if avg_loss < self.best_loss:
                        self.best_loss = avg_loss  # tracked per run; not a selection criterion when plain CE exists
                        in_diffusion = self._diffusion_start is None or self.global_step >= self._diffusion_start
                        if not math.isfinite(self.best_plain_ce) and in_diffusion:
                            # no evaluation ever produced a plain CE: fall back to the old raw-loss criterion, gated on
                            # the diffusion stage like the plain-CE path (see _log_eval_metrics)
                            self._save(self.ckpt_dir / "best.pt", avg_loss, epoch)
                            if tc.hub_repo_id and tc.hub_push_every_ckpt:
                                self._push_checkpoint_to_hub(self.ckpt_dir / "best.pt")

            if stopped:
                if self.is_main_process:
                    self._save(
                        last_ckpt, loss_val, epoch
                    )  # cursor = the batch just trained on: resume continues from there
                    print(f"stopped at max_steps={tc.max_steps}; rerun the same command to continue")
            elif self.is_main_process:
                # last.pt stays on disk even after a clean finish (never unlink it): the run folder always carries the
                # final state, so weights syncs and evaluations never need to look elsewhere; rerunning the same command
                # on a finished run is a no-op that lands straight at the end
                self._flush_checkpoint_writes()
            finished = not stopped
            # final eval on the converged weights (skip if the last step already evaluated)
            if eval_every_steps > 0 and self.global_step % eval_every_steps != 0:
                self.evaluate()  # all ranks join the all_reduce inside
        finally:
            self._flush_checkpoint_writes()
            self.metrics.event(
                "end",
                step=self.global_step,
                completed=finished,
                seconds=time.time() - started,
                skipped_nonfinite=self.stability.skips - skip_baseline,
                best_loss=self.best_loss if math.isfinite(self.best_loss) else None,
            )
            self.metrics.close()
            if self.writer is not None:
                self.writer.flush()
                self.writer.close()

        return self.log_rows

    _HEARTBEAT_INTERVAL_SEC = 15  # how long the ddp log can stay quiet before a heartbeat fires

    @staticmethod
    def _heartbeat_due(now: float, last_activity: float, interval: float) -> bool:
        """True once the log has been quiet for longer than interval (e.g. mid-compile step)."""
        return now - last_activity > interval

    def _run_via_ddp(
        self,
        action: str,
        n_proc=None,
        progress_callback=None,
        phase_callback=None,
        resume: bool = True,
        action_kwargs: dict | None = None,
    ) -> dict:
        """Spawns a torchrun job (one GPU per rank), shared by train() and summary()."""
        tc = self.train_config
        log_path = Path(tc.run_dir) / f"{action}_ddp.log"
        log_path.unlink(missing_ok=True)  # fresh log so step replay below never sees stale lines
        proc = launch_ddp(
            *self._ddp_snapshot, n_proc=n_proc, resume=resume, wait=False, action=action, action_kwargs=action_kwargs
        )
        index = 0
        start = last_activity = time.monotonic()
        while proc.poll() is None:
            new_index = self._replay_ddp_log(log_path, index, progress_callback, phase_callback)
            now = time.monotonic()
            if new_index != index:
                index, last_activity = new_index, now
            elif phase_callback is not None and self._heartbeat_due(now, last_activity, self._HEARTBEAT_INTERVAL_SEC):
                phase_callback(f"still working ({int(now - start)}s elapsed, no new log lines yet)")
                last_activity = now
            time.sleep(0.25)
        index = self._replay_ddp_log(log_path, index, progress_callback, phase_callback)
        if proc.returncode != 0:
            raise RuntimeError(f"DDP {action} failed (see {log_path})")
        return self._load_ddp_results(Path(tc.run_dir))

    @staticmethod
    def _replay_ddp_log(log_path: Path, index: int, progress_callback, phase_callback=None) -> int:
        """Feeds progress_callback/phase_callback from lines freshly written by rank-0."""
        if log_path.exists():
            lines = log_path.read_text().splitlines()
            for line in lines[index:]:
                KairosMultimodalPipeline._replay_ddp_log_line(line, progress_callback, phase_callback)
                index += 1
        return index

    @staticmethod
    def _replay_ddp_log_line(line: str, progress_callback, phase_callback) -> None:
        parts = line.split()
        if progress_callback is not None and len(parts) >= 4 and parts[0] == "step":
            step_total = parts[1].split("/", 1)
            if len(step_total) == 2:
                try:
                    step, total, loss_val = int(step_total[0]), int(step_total[1]), float(parts[3])
                except ValueError:
                    return
                KairosMultimodalPipeline._safe_call(progress_callback, step, total, loss_val)
        elif phase_callback is not None and len(parts) >= 2 and parts[0] == "phase":
            KairosMultimodalPipeline._safe_call(phase_callback, parts[1])
        elif phase_callback is not None:
            parsed = parse_autotune_line(line)
            if parsed is not None:
                kind, text = parsed
                KairosMultimodalPipeline._safe_call(phase_callback, f"autotuning {text}" if kind == "kernel" else text)

    @staticmethod
    def _safe_call(callback, *args) -> None:
        """A broken progress/phase callback must never derail monitoring of the real DDP job."""
        try:
            callback(*args)
        except Exception:  # noqa: BLE001, S110 – intentionally swallowed
            pass

    @staticmethod
    def _load_ddp_results(run_dir: Path) -> dict:
        res_path = run_dir / "ddp_job" / "results.pkl"
        if not res_path.exists():
            raise RuntimeError(f"DDP job finished but no {res_path} was written")
        with res_path.open("rb") as f:
            return pickle.load(f)

    def locate_nan_source(self) -> dict | None:
        """Re-runs the last non-finite batch with hooks to find which module first (including its cache)."""
        if self.stability.last_batch is None:
            return None
        return locate_first_nonfinite_module(
            self.model,
            lambda: self.hf_trainer.compute_loss(
                self.model, self.stability.last_batch, cache_params=self.stability.last_cache
            ),
        )

    def inspect_batch(self, n: int = 1, from_loader: bool = True) -> list[dict]:
        """Pulls `n` real post-tokenization batches and reports per row: text, modalities, id."""
        self._require_built()
        vocab_size = len(self.tokenizer)
        num_modalities = self.model_config.num_modalities
        reports = []

        loader = self.loader if from_loader else [next(iter(self.loader))]
        for batch_idx, batch in enumerate(loader):
            if batch_idx >= n:
                break
            input_ids = batch["input_ids"]
            modality_ids = batch.get("modality_ids")
            pad_mask = batch.get("mask")
            prompt_len = batch.get("prompt_len")

            for row in range(input_ids.size(0)):
                row_ids = input_ids[row]
                row_modality = modality_ids[row] if modality_ids is not None else None

                oob_token = ((row_ids < 0) | (row_ids >= vocab_size)).nonzero(as_tuple=True)[0]
                oob_modality = (
                    ((row_modality < 0) | (row_modality >= num_modalities)).nonzero(as_tuple=True)[0]
                    if row_modality is not None
                    else torch.empty(0, dtype=torch.long)
                )

                text_mask = (row_modality == int(Modality.TEXT)) if row_modality is not None else None
                text_ids = row_ids[text_mask] if text_mask is not None else row_ids
                try:
                    text_preview = self.tokenizer.decode(text_ids.tolist(), skip_special_tokens=True)[:200]
                except Exception as e:  # noqa: BLE001 - best-effort preview
                    text_preview = f"<decode failed: {e}>"

                modality_counts = {}
                if row_modality is not None:
                    values, counts = row_modality.unique(return_counts=True)
                    modality_counts = dict(zip(values.tolist(), counts.tolist()))

                # a long run of the same
                real_len = int(pad_mask[row].sum()) if pad_mask is not None else row_ids.size(0)
                run_lengths = _consecutive_run_lengths(row_ids[:real_len])
                max_run_id, max_run_len = max(run_lengths.items(), key=lambda kv: kv[1]) if run_lengths else (None, 0)
                id_values, id_counts = row_ids[:real_len].unique(return_counts=True)
                top_ids = sorted(zip(id_values.tolist(), id_counts.tolist()), key=lambda kv: -kv[1])[:5]

                reports.append(
                    {
                        "batch": batch_idx,
                        "row": row,
                        "seq_len": row_ids.size(0),
                        "prompt_len": int(prompt_len[row]) if prompt_len is not None else None,
                        "pad_frac": float(1 - pad_mask[row].float().mean()) if pad_mask is not None else None,
                        "modality_counts": modality_counts,
                        "token_id_range": (int(row_ids.min()), int(row_ids.max())),
                        "out_of_bounds": {
                            "token_ids": oob_token.tolist(),  # ids outside [0, vocab)
                            "modality_ids": oob_modality.tolist(),  # ids outside valid range
                        },
                        "text_preview": text_preview,
                        "input_ids": row_ids.tolist(),  # raw ids, as fed to the model
                        "modality_ids": row_modality.tolist() if row_modality is not None else None,
                        "top_token_ids": top_ids,  # most frequent ids
                        "max_repeat_run": {"id": max_run_id, "length": max_run_len},
                    }
                )

        return reports

    def run_config_dict(self) -> dict:
        """model/train/data config as a plain JSON-safe dict; the actual hyperparameters behind."""
        dc = asdict(self.data_config)
        for key, count_attr in (
            ("text_examples", "_text_examples_count"),
            ("multimodal_examples", "_multimodal_examples_count"),
        ):
            if dc.get(key) is not None:
                dc[key] = f"<{len(dc[key])} examples, omitted>"
            elif getattr(self.data_config, count_attr, None):
                # already freed by _build_dataset (see there) — report the count we stashed.
                dc[key] = f"<{getattr(self.data_config, count_attr)} examples, freed after tokenizing>"
        edc = asdict(self.eval_data_config) if self.eval_data_config is not None else None
        if edc is not None:
            for key, count_attr in (
                ("text_examples", "_text_examples_count"),
                ("multimodal_examples", "_multimodal_examples_count"),
            ):
                if edc.get(key) is not None:
                    edc[key] = f"<{len(edc[key])} examples, omitted>"
                elif getattr(self.eval_data_config, count_attr, None):
                    edc[key] = f"<{getattr(self.eval_data_config, count_attr)} examples, freed after tokenizing>"
        return {
            "model_config": self.model_config.to_dict(),
            "train_config": asdict(self.train_config),
            "data_config": dc,
            "eval_data_config": edc,
        }

    def _flush_checkpoint_writes(self) -> None:
        """Waits for pending async checkpoint writes; re-raises the first failure instead of losing it."""
        while self._pending_ckpt_futures:
            self._pending_ckpt_futures.pop(0).result()

    def _save(self, path: Path, loss_val: float, epoch: int = 1, wait: bool = True):
        """Clones state (fast) then writes off the main thread; wait=True blocks until it lands."""
        payload = {
            "step": self.global_step,
            "epoch": epoch,
            "model_state": copy.deepcopy(self.model.state_dict()),
            "optimizer_state": copy.deepcopy(self.optimizer.state_dict()),
            "scheduler_state": copy.deepcopy(self.scheduler.state_dict()),
            "loss": loss_val,
            "config": self.model_config.to_dict(),
            "train_config": asdict(self.train_config),
            "epoch_batch": self._cursor[0],  # batches of `epoch` already trained on
            "epoch_loss": self._cursor[1],
            "tokens_seen": self._tokens_seen,
            "best_plain_ce": self.best_plain_ce if math.isfinite(self.best_plain_ce) else None,
            "rng": _rng_state(),
        }
        self._pending_ckpt_futures.append(self._ckpt_executor.submit(torch.save, payload, path))
        if wait:
            self._flush_checkpoint_writes()

    def load_checkpoint(self, path: str):
        """Loads a local .pt checkpoint into the built model/optimizer/scheduler."""
        self._require_built()
        ckpt = torch.load(path, map_location="cpu")
        self.model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state"])
        self.global_step = ckpt.get("step", self.global_step)
        return ckpt

    def _adopt_resume(self, ckpt: dict) -> int:
        """Remembers where a checkpoint stopped (batch in the epoch, random state) and returns the epoch to start at."""
        self._tokens_seen = int(ckpt.get("tokens_seen", 0))
        # older checkpoints have no best_plain_ce: the criterion restarts empty, same as a fresh run
        best_plain_ce = ckpt.get("best_plain_ce")
        self.best_plain_ce = float(best_plain_ce) if best_plain_ce is not None else float("inf")
        self._resume = {
            "epoch_batch": int(ckpt.get("epoch_batch", 0)),
            "epoch_loss": float(ckpt.get("epoch_loss", 0.0)),
            "rng": ckpt.get("rng"),
        }
        return ckpt.get("epoch", 1)

    def _safe_resume(self, path: Path) -> int:
        # an incompatible checkpoint (different model_config) starts fresh
        try:
            ckpt = self.load_checkpoint(str(path))
            return self._adopt_resume(ckpt)
        except RuntimeError as e:
            warnings.warn(f"{path} is incompatible with the current model_config, starting fresh: {e}", stacklevel=2)
            return 1

    # ------------------------------------------------------------- hf hub
    def generate(self, prompt_ids, max_new_tokens=64, modality=Modality.TEXT, seed=None, **kwargs):
        """Block-diffusion continuation of a prompt; wraps generate() with device/AMP handling."""
        self._require_built()
        if seed is not None:
            torch.manual_seed(seed)
        prompt = torch.as_tensor(prompt_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        modality_ids = torch.full_like(prompt, int(modality))
        self.model.eval()
        try:
            with self._autocast():
                out = self.model.generate(
                    input_ids=prompt,
                    modality_ids=modality_ids,
                    max_new_tokens=max_new_tokens,
                    **kwargs,
                )
        finally:
            self.model.train()
        sequences = out.sequences if hasattr(out, "sequences") else out
        return sequences[0].tolist()

    def _push_metrics_to_hub(self):
        """Uploads metrics.jsonl next to the checkpoints, so the loss values are on the Hub too (best effort)."""
        path = self.ckpt_dir.parent / "metrics.jsonl"
        if not path.exists():
            return
        from huggingface_hub import HfApi

        prefix = f"{self.train_config.hub_subfolder}/" if self.train_config.hub_subfolder else ""
        try:
            HfApi().upload_file(
                path_or_fileobj=str(path), path_in_repo=f"{prefix}metrics.jsonl", repo_id=self.train_config.hub_repo_id
            )
        except Exception as e:  # noqa: BLE001 - a failed upload of the log must not stop the training
            print(f"could not upload metrics.jsonl: {e}")

    def _push_checkpoint_to_hub(self, path: Path):
        from huggingface_hub import HfApi

        prefix = f"{self.train_config.hub_subfolder}/" if self.train_config.hub_subfolder else ""
        HfApi().upload_file(
            path_or_fileobj=str(path),
            path_in_repo=f"{prefix}checkpoints/{path.name}",
            repo_id=self.train_config.hub_repo_id,
        )

    def load_checkpoint_from_hub(self, repo_id: str, filename: str = "checkpoints/last.pt"):
        """Downloads a checkpoint from a HF hub repo and loads it, same."""
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id, filename)
        return self.load_checkpoint(path)

    def _try_resume_from_hub(self, repo_id: str):
        # best-effort: no checkpoint on the repo
        prefix = f"{self.train_config.hub_subfolder}/" if self.train_config.hub_subfolder else ""
        try:
            return self.load_checkpoint_from_hub(repo_id, f"{prefix}checkpoints/last.pt")
        except Exception:  # noqa: BLE001 — no hub checkpoint yet, start fresh
            return None

    def push_to_hub(
        self, repo_id: str, private: bool = False, license: str = "apache-2.0", subfolder: str | None = None
    ):
        """Pushes model, config, checkpoints, logs, and a model card to the hub."""
        from huggingface_hub import HfApi

        self._require_built()
        subfolder = subfolder or self.train_config.hub_subfolder
        prefix = f"{subfolder}/" if subfolder else ""
        api = HfApi()
        api.create_repo(repo_id, private=private, exist_ok=True)

        self.model_config.register_for_auto_class()
        self.model.register_for_auto_class("AutoModelForCausalLM")

        # save_pretrained + upload_folder honors the subfolder
        export_dir = Path(self.train_config.run_dir) / "hf_export"
        export_dir.mkdir(parents=True, exist_ok=True)
        # tied SWA/DeltaNet weights break save_pretrained's tied-weight logic
        self.model_config.save_pretrained(str(export_dir))
        torch.save(self.model.state_dict(), export_dir / "pytorch_model.bin")
        api.upload_folder(repo_id=repo_id, folder_path=str(export_dir), path_in_repo=subfolder or ".")

        if self.ckpt_dir.exists():
            api.upload_folder(repo_id=repo_id, folder_path=str(self.ckpt_dir), path_in_repo=f"{prefix}checkpoints")
        if self.tb_dir.exists():
            api.upload_folder(repo_id=repo_id, folder_path=str(self.tb_dir), path_in_repo=f"{prefix}tensorboard")

        api.upload_file(
            path_or_fileobj=json.dumps(self.run_config_dict(), indent=2).encode("utf-8"),
            path_in_repo=f"{prefix}training_config.json",
            repo_id=repo_id,
        )
        api.upload_file(
            path_or_fileobj=self._model_card(repo_id, license).encode("utf-8"),
            path_in_repo=f"{prefix}README.md",
            repo_id=repo_id,
        )
        return repo_id

    def _model_card(self, repo_id: str, license: str) -> str:
        template_path = Path(__file__).parent / "templates" / "model_card.md"
        mc = self.model_config
        best_loss = self.best_loss if self.best_loss != float("inf") else "n/a"
        return template_path.read_text().format(
            license=license,
            name=repo_id.split("/")[-1],
            repo_id=repo_id,
            d_model=getattr(mc, "d_model", "?"),
            n_layers=getattr(mc, "n_layers", "?"),
            n_routed_experts=getattr(mc, "n_routed_experts", "?"),
            n_shared_experts=getattr(mc, "n_shared_experts", "?"),
            num_experts_per_tok=getattr(mc, "num_experts_per_tok", "?"),
            vocab_size=mc.vocab_size,
            best_loss=best_loss,
            global_step=self.global_step,
        )

    # ------------------------------------------------------------- checks
    def check_per_modality_loss(self, n_batches: int = 1) -> dict[str, float]:
        """Diffusion loss averaged per modality, so a router-ignored modality is caught."""
        self._require_built()
        self.model.eval()
        losses_by_modality: dict[str, list[float]] = defaultdict(list)

        seen = 0
        with torch.no_grad():
            for batch in self.loader:
                batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
                for name, loss_val in self._per_modality_loss_for_batch(batch).items():
                    losses_by_modality[name].append(loss_val)
                seen += 1
                if seen >= n_batches:
                    break

        self.model.train()
        return {name: sum(v) / len(v) for name, v in losses_by_modality.items()}

    def _per_modality_loss_for_batch(self, batch: dict) -> dict[str, float]:
        x0 = batch["input_ids"]
        prompt_len = batch["prompt_len"]
        modality_ids = batch.get("modality_ids")
        pad_mask = batch.get("mask")
        if modality_ids is None:
            return {}

        noise_mask, p = make_diffusion_mask(x0, prompt_len, pad_mask)
        if not noise_mask.any():
            return {}

        per_token_loss, _, _, _ = compute_masked_diffusion_losses(self.model, x0, noise_mask, p, modality_ids)

        out = {}
        modality_at_noised = modality_ids[noise_mask]
        for m in modality_at_noised.unique().tolist():
            sel = modality_at_noised == m
            out[Modality(m).name] = per_token_loss[sel].mean().item()
        return out
