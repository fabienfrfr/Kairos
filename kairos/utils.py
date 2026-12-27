"""Compute-cost helpers: parameter counts, memory footprint, step-time estimation."""

from __future__ import annotations

import contextlib
import sys
import threading
import time
from dataclasses import dataclass

import torch


def locate_first_nonfinite_module(model, forward_fn) -> dict | None:
    """Runs forward_fn() with hooks on every submodule and returns diagnostics for the."""
    found: dict | None = None
    handles = []

    def _make_hook(name):
        def _hook(module, inputs, output):
            nonlocal found
            if found is not None:
                return
            tensors = output if isinstance(output, (tuple, list)) else [output]
            for t in tensors:
                if isinstance(t, torch.Tensor) and t.is_floating_point() and not torch.isfinite(t).all():
                    found = {
                        "module": name,
                        "module_type": type(module).__name__,
                        "nan_frac": float(torch.isnan(t).float().mean()),
                        "inf_frac": float(torch.isinf(t).float().mean()),
                    }
                    return

        return _hook

    for name, module in model.named_modules():
        if name:  # skip the root module itself,
            handles.append(module.register_forward_hook(_make_hook(name)))

    try:
        forward_fn()
    finally:
        for h in handles:
            h.remove()

    return found


def real_module_breakdown(model) -> list[dict]:
    """Per top-level submodule param bytes, deduped by storage identity; reports sharing counts."""
    seen_storage: dict[int, str] = {}  # storage id -> first module name that claimed it
    breakdown = []
    for name, module in model.named_children():
        unique_bytes = 0
        shared_bytes = 0
        n_params = 0
        for p in module.parameters():
            sid = p.untyped_storage().data_ptr()
            nbytes = p.numel() * p.element_size()
            n_params += p.numel()
            if sid in seen_storage:
                shared_bytes += nbytes  # storage already counted under another top-level name
            else:
                seen_storage[sid] = name
                unique_bytes += nbytes
        # detect internal repetition (e.g. shared backbone): count slots sharing the same storage
        n_slots = sum(1 for _ in module.modules())
        n_unique_instances = len({id(m) for m in module.modules()})
        breakdown.append(
            {
                "name": name,
                "n_params": n_params,
                "unique_bytes": unique_bytes,
                "shared_bytes": shared_bytes,  # counted elsewhere too — informational only
                "n_module_slots": n_slots,
                "n_unique_module_instances": n_unique_instances,
            }
        )
    return breakdown


def process_peak_rss_mb() -> float:
    """Peak resident memory of this process in MiB (Linux, macOS and Windows); 0.0 if unavailable."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return counters.PeakWorkingSetSize / (1024 * 1024)
        except Exception:  # noqa: BLE001 - diagnostic only
            return 0.0
        return 0.0
    try:
        import resource
    except ImportError:  # platforms without POSIX resource
        return 0.0
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return ru / 1024 if sys.platform != "darwin" else ru / (1024 * 1024)


def _process_rss_mb() -> float:
    """Current process resident memory in MB; live via /proc/self/status, else peak RSS."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024  # kB -> MB
    except FileNotFoundError:
        pass
    return process_peak_rss_mb()


def _tensor_bytes(x) -> int:
    if isinstance(x, torch.Tensor):
        return x.numel() * x.element_size()
    if isinstance(x, (list, tuple)):
        return sum(_tensor_bytes(t) for t in x)
    return 0


@dataclass
class DetailedMemoryReport:
    """Real, measured (not estimated) memory footprint of one train step."""

    unique_param_bytes: int
    module_breakdown: list[dict]
    grad_bytes: int
    optimizer_state_bytes: int
    activation_bytes_forward: int  # sum of every module's output tensor(s), one forward pass
    largest_activation: tuple[str, int]  # (module name, bytes) of the single biggest output
    rss_before_mb: float
    rss_after_forward_mb: float
    rss_after_backward_mb: float
    rss_after_optimizer_step_mb: float
    device: str

    def __str__(self) -> str:
        lines = [
            "Kairos detailed memory report (measured, not estimated)",
            "----------------------------------------------------------",
            f"Device:                        {self.device}",
            f"Unique param bytes (deduped):  {self.unique_param_bytes / 1e6:.1f} MB",
            f"Gradient bytes (measured):     {self.grad_bytes / 1e6:.1f} MB",
            f"Optimizer state (measured):    {self.optimizer_state_bytes / 1e6:.1f} MB",
            f"Activation bytes (1 fwd pass): {self.activation_bytes_forward / 1e6:.1f} MB",
            f"  largest single activation:   {self.largest_activation[0]} ({self.largest_activation[1] / 1e6:.1f} MB)",
            "",
            "Process RSS (real OS memory, /proc/self/status VmRSS):",
            f"  before step:                 {self.rss_before_mb:.1f} MB",
            (
                f"  after forward:                {self.rss_after_forward_mb:.1f} MB "
                f"(+{self.rss_after_forward_mb - self.rss_before_mb:.1f} MB)"
            ),
            (
                f"  after backward:               {self.rss_after_backward_mb:.1f} MB "
                f"(+{self.rss_after_backward_mb - self.rss_after_forward_mb:.1f} MB)"
            ),
            (
                f"  after optimizer.step():       {self.rss_after_optimizer_step_mb:.1f} MB "
                f"(+{self.rss_after_optimizer_step_mb - self.rss_after_backward_mb:.1f} MB)"
            ),
            "",
            "Per top-level module (unique bytes, shared modules counted once):",
        ]
        for row in sorted(self.module_breakdown, key=lambda r: -r["unique_bytes"]):
            if row["unique_bytes"] == 0 and row["shared_bytes"] == 0:
                continue
            tag = ""
            if row["n_unique_module_instances"] < row["n_module_slots"]:
                tag = f"  [SHARED: {row['n_module_slots']} slots -> {row['n_unique_module_instances']} unique instance(s)]"
            lines.append(f"  {row['name']:<16} {row['unique_bytes'] / 1e6:8.1f} MB{tag}")
        accounted = (
            self.unique_param_bytes + self.grad_bytes + self.optimizer_state_bytes + self.activation_bytes_forward
        )
        unaccounted = (self.rss_after_optimizer_step_mb - self.rss_before_mb) * 1e6 - accounted
        lines += [
            "",
            f"Sum of measured components:    {accounted / 1e6:.1f} MB",
            f"Actual RSS growth this step:   {(self.rss_after_optimizer_step_mb - self.rss_before_mb):.1f} MB",
            f"Unaccounted (dataloader/cache/Arrow mmap/fragmentation/etc): {unaccounted / 1e6:.1f} MB",
        ]
        return "\n".join(lines)


def detailed_memory_report(model, optimizer, loss_fn, device, autocast_ctx=None, scaler=None) -> DetailedMemoryReport:
    """Runs one real forward+backward+optimizer-step, measures actual memory; model left mutated"""
    import gc

    autocast_ctx = autocast_ctx or contextlib.nullcontext

    module_breakdown = real_module_breakdown(model)
    unique_param_bytes = sum(r["unique_bytes"] for r in module_breakdown)

    activation_bytes = 0
    largest = ("(none)", 0)
    handles = []

    def _make_hook(name):
        def _hook(module, inputs, output):
            nonlocal activation_bytes, largest
            n = _tensor_bytes(output)
            activation_bytes += n
            if n > largest[1]:
                largest = (name, n)

        return _hook

    for name, module in model.named_modules():
        if name and sum(1 for _ in module.children()) == 0:  # leaf modules only
            handles.append(module.register_forward_hook(_make_hook(name)))

    gc.collect()
    rss_before = _process_rss_mb()

    optimizer.zero_grad()
    try:
        with autocast_ctx():
            loss = loss_fn()
    finally:
        for h in handles:
            h.remove()
    rss_after_forward = _process_rss_mb()

    if scaler is not None:
        scaler.scale(loss).backward()
    else:
        loss.backward()
    rss_after_backward = _process_rss_mb()

    grad_bytes = 0
    seen = set()
    for p in model.parameters():
        if p.grad is not None:
            sid = p.grad.untyped_storage().data_ptr()
            if sid not in seen:
                seen.add(sid)
                grad_bytes += p.grad.numel() * p.grad.element_size()

    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    rss_after_optimizer_step = _process_rss_mb()

    optimizer_state_bytes = 0
    seen_opt = set()
    for state in optimizer.state.values():
        for v in state.values():
            if isinstance(v, torch.Tensor):
                sid = v.untyped_storage().data_ptr()
                if sid not in seen_opt:
                    seen_opt.add(sid)
                    optimizer_state_bytes += v.numel() * v.element_size()

    return DetailedMemoryReport(
        unique_param_bytes=unique_param_bytes,
        module_breakdown=module_breakdown,
        grad_bytes=grad_bytes,
        optimizer_state_bytes=optimizer_state_bytes,
        activation_bytes_forward=activation_bytes,
        largest_activation=largest,
        rss_before_mb=rss_before,
        rss_after_forward_mb=rss_after_forward,
        rss_after_backward_mb=rss_after_backward,
        rss_after_optimizer_step_mb=rss_after_optimizer_step,
        device=str(device),
    )


@dataclass
class ModuleTimeReport:
    """Wall-clock time per module: fwd+bwd self-time (excludes children), avg over n_steps."""

    rows: list[dict]  # {name, module_type, fwd_ms, bwd_ms, self_ms, calls}
    step_ms: float
    device: str

    def __str__(self) -> str:
        tracked = sum(r["self_ms"] for r in self.rows)
        untracked = max(0.0, self.step_ms - tracked)
        lines = [
            "Kairos per-module time report (measured, self-time excludes children)",
            "------------------------------------------------------------------------",
            f"Device:            {self.device}",
            f"Total step time:   {self.step_ms:.1f} ms",
            f"Tracked (fwd+bwd of all hooked modules): {tracked:.1f} ms",
            f"Untracked (optimizer.step/zero_grad/hook overhead/glue): {untracked:.1f} ms",
            "",
            f"{'module':<42} {'type':<22} {'fwd ms':>9} {'bwd ms':>9} {'total ms':>9} {'%':>6}  calls",
        ]
        ordered = sorted(self.rows, key=lambda r: -r["self_ms"])
        for row in ordered:
            pct = 100 * row["self_ms"] / self.step_ms if self.step_ms else 0.0
            lines.append(
                f"  {row['name']:<40} {row['module_type']:<22} {row['fwd_ms']:9.2f} {row['bwd_ms']:9.2f} "
                f"{row['self_ms']:9.2f} {pct:5.1f}%  x{row['calls']}"
            )
        return "\n".join(lines)


def profile_module_time(model, forward_fn, device, n_steps: int = 3) -> ModuleTimeReport:
    """Hooks every submodule; times forward and backward self-duration (exclusive of children)."""
    is_cuda = torch.device(device).type == "cuda"
    stats: dict[str, dict] = {}
    fwd_stack: list[list] = []  # each frame: [name, start_time, child_time_accum]
    bwd_stack: list[list] = []
    handles = []

    def _sync():
        if is_cuda:
            torch.cuda.synchronize()

    def _row(name, module_type):
        return stats.setdefault(name, {"module_type": module_type, "fwd_ms": 0.0, "bwd_ms": 0.0, "calls": 0})

    def _fwd_pre(name):
        def _hook(module, inputs):
            _sync()
            fwd_stack.append([name, time.perf_counter(), 0.0])

        return _hook

    def _fwd_post(name, module_type):
        def _hook(module, inputs, output):
            _sync()
            _, start, child_time = fwd_stack.pop()
            total = time.perf_counter() - start
            if fwd_stack:
                fwd_stack[-1][2] += total
            row = _row(name, module_type)
            row["fwd_ms"] += max(0.0, total - child_time) * 1000
            row["calls"] += 1

        return _hook

    def _bwd_pre(name):
        def _hook(module, grad_output):
            _sync()
            bwd_stack.append([name, time.perf_counter(), 0.0])

        return _hook

    def _bwd_post(name, module_type):
        def _hook(module, grad_input, grad_output):
            _sync()
            _, start, child_time = bwd_stack.pop()
            total = time.perf_counter() - start
            if bwd_stack:
                bwd_stack[-1][2] += total
            row = _row(name, module_type)
            row["bwd_ms"] += max(0.0, total - child_time) * 1000

        return _hook

    for name, module in model.named_modules():
        if not name:  # skip the root module itself
            continue
        handles.append(module.register_forward_pre_hook(_fwd_pre(name)))
        handles.append(module.register_forward_hook(_fwd_post(name, type(module).__name__)))
        handles.append(module.register_full_backward_pre_hook(_bwd_pre(name)))
        handles.append(module.register_full_backward_hook(_bwd_post(name, type(module).__name__)))

    try:
        forward_fn()  # untimed warmup: absorbs lazy init/allocator warmup noise
        stats.clear()
        _sync()
        t0 = time.perf_counter()
        for _ in range(n_steps):
            forward_fn()
        _sync()
        step_ms = (time.perf_counter() - t0) * 1000 / n_steps
    finally:
        for h in handles:
            h.remove()

    rows = []
    for name, row in stats.items():
        fwd_ms = row["fwd_ms"] / n_steps
        bwd_ms = row["bwd_ms"] / n_steps
        rows.append(
            {
                "name": name,
                "module_type": row["module_type"],
                "fwd_ms": fwd_ms,
                "bwd_ms": bwd_ms,
                "self_ms": fwd_ms + bwd_ms,
                "calls": row["calls"],
            }
        )
    return ModuleTimeReport(rows=rows, step_ms=step_ms, device=str(device))


def format_duration(seconds: float | None) -> str:
    """Formats seconds as e.g."""
    if seconds is None:
        return "n/a"
    seconds = round(seconds)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    parts = []
    if hours:
        parts.append(f"{hours}h")
    if hours or minutes:
        parts.append(f"{minutes}m")
    parts.append(f"{secs}s")
    return " ".join(parts)


def count_parameters(model) -> tuple[int, int]:
    """Returns (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def count_active_parameters(model, num_experts_per_tok: int | None = None, num_local_experts: int | None = None) -> int:
    """MoE-aware param count actually touched per forward pass: dense params unchanged if."""
    total = sum(p.numel() for p in model.parameters())
    if not num_experts_per_tok or not num_local_experts:
        return total
    expert_params = sum(p.numel() for n, p in model.named_parameters() if ".experts." in n)
    ratio = num_experts_per_tok / num_local_experts
    return round(total - expert_params + expert_params * ratio)


def estimate_param_memory_mb(total_params: int, bytes_per_param: int = 4) -> float:
    """Raw weight storage in MB, fp32 by default."""
    return total_params * bytes_per_param / (1024**2)


def estimate_optimizer_memory_mb(trainable_params: int, optimizer_states: int = 2, bytes_per_param: int = 4) -> float:
    """AdamW optimizer state in MB: optimizer_states buffers (m, v) per trainable param."""
    return trainable_params * optimizer_states * bytes_per_param / (1024**2)


def parse_autotune_line(line: str) -> tuple[str, str] | None:
    """Returns (kind, text) for a raw Triton autotuning line ('kernel' or 'done'), else None."""
    if line.startswith("Autotuning kernel "):
        return "kernel", line[len("Autotuning kernel ") :].split(" ", 1)[0]
    if line.startswith("finished after "):
        return "done", line
    return None


_LOADING_TICK_SEC = 1.0  # how often the heartbeat updates the bar before real Triton output arrives


class _AutotuneRelay:
    """Reformats Triton's own real autotuning stdout into a live tqdm status (no invented data)."""

    def __init__(self, bar):
        self._bar = bar
        self._buf = ""
        self._seen_kernels = set()
        self._seen_any = False
        self._lock = threading.Lock()

    def write(self, chunk: str) -> None:
        self._buf += chunk
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            try:
                self._handle_line(line.strip())
            except Exception:  # noqa: BLE001, S110 – display hiccup must never break the real step_fn()
                pass

    def _handle_line(self, line: str) -> None:
        parsed = parse_autotune_line(line)
        if parsed is None:
            return
        kind, text = parsed
        with self._lock:
            self._seen_any = True
            if kind == "kernel":
                self._seen_kernels.add(text)
                self._bar.set_description(f"autotuning {text} ({len(self._seen_kernels)} kernels so far)")
            else:
                self._bar.set_postfix_str(text)
            self._bar.refresh()

    def tick(self, elapsed: float) -> None:
        """Called from a background thread; only fires before any real output has arrived."""
        try:
            with self._lock:
                if not self._seen_any:
                    self._bar.set_postfix_str(f"loading triton / compiling... {elapsed:.0f}s")
                    self._bar.refresh()
        except Exception:  # noqa: BLE001, S110 – display hiccup must never crash the thread
            pass

    def flush(self) -> None:
        pass


@contextlib.contextmanager
def _heartbeat_and_redirect(relay: _AutotuneRelay):
    """Ticks relay with elapsed time on a background thread while stdout is captured."""
    stop = threading.Event()
    start = time.perf_counter()

    def _ticker() -> None:
        while not stop.wait(_LOADING_TICK_SEC):
            relay.tick(time.perf_counter() - start)

    ticker = threading.Thread(target=_ticker, daemon=True)
    ticker.start()
    try:
        with contextlib.redirect_stdout(relay):
            yield
    finally:
        stop.set()
        ticker.join()


def _run_step_with_heartbeat(step_fn, relay: _AutotuneRelay) -> None:
    """Runs step_fn(), ticking relay with elapsed time while nothing real has printed yet."""
    with _heartbeat_and_redirect(relay):
        step_fn()


@contextlib.contextmanager
def relay_autotune_output(desc: str = "compiling"):
    """Wraps a block of code: relays Triton's real autotuning stdout into a live tqdm status."""
    from tqdm.auto import tqdm

    with tqdm(total=0, desc=desc, bar_format="{desc}: {postfix}", leave=True) as bar:
        relay = _AutotuneRelay(bar)
        with _heartbeat_and_redirect(relay):
            yield


def benchmark_step_time(step_fn, n_steps: int = 5, warmup: int = 1) -> float | None:
    """Average seconds/step over n_steps calls; relays Triton's real autotuning output live."""
    if n_steps <= 0:
        return None
    from tqdm.auto import tqdm

    try:
        with tqdm(total=warmup + n_steps, desc="benchmark", leave=True) as bar:
            relay = _AutotuneRelay(bar)
            for _ in range(warmup):
                _run_step_with_heartbeat(step_fn, relay)
                bar.update(1)
            start = time.perf_counter()
            for _ in range(n_steps):
                _run_step_with_heartbeat(step_fn, relay)
                bar.update(1)
            elapsed = time.perf_counter() - start
    except StopIteration:
        return None
    return elapsed / n_steps


def make_progress_callback(desc: str = "training", stage_fn=None):
    """Returns a (step, total, loss) callback for pipe.train(); optional stage_fn(step) adds a postfix."""
    from tqdm.auto import tqdm

    state = {"bar": None}

    def _ensure_bar(total=None):
        if state["bar"] is None:
            state["bar"] = tqdm(total=total, desc=desc, leave=True)
        elif total is not None and state["bar"].total != total:
            state["bar"].total = total
        return state["bar"]

    def _callback(step: int, total: int, loss_val: float) -> None:
        bar = _ensure_bar(total)
        bar.n = step
        postfix = {"loss": f"{loss_val:.4f}"}
        if stage_fn is not None:
            postfix["stage"] = stage_fn(step)
        bar.set_postfix(**postfix)
        bar.refresh()
        if step >= total:
            bar.close()

    def _phase(name: str) -> None:
        bar = _ensure_bar()
        bar.set_description(f"{desc} ({name})")
        bar.refresh()

    _callback.phase = _phase
    return _callback


@dataclass
class TrainingSummary:
    """Snapshot of a run's compute cost: param counts, memory footprint, and (optional)."""

    total_params: int
    trainable_params: int
    active_params: int
    param_memory_mb: float
    optimizer_memory_mb: float
    total_memory_mb: float
    steps_per_epoch: int
    epochs: int
    total_steps: int
    avg_step_time_sec: float | None = None
    estimated_total_time_sec: float | None = None
    measured_memory: bool = False
    n_gpus: int = 1  # DDP world size assumed for steps_per_epoch/estimated_total_time_sec
    single_gpu_benchmark: bool = False  # avg_step_time_sec was measured on 1 GPU, not real DDP
    attn_impl: str | None = None
    delta_rule_backend: str | None = None
    causal_conv1d_backend: str | None = None

    def __str__(self) -> str:
        mem_label = "Measured" if self.measured_memory else "Est."
        lines = [
            "Kairos training summary",
            "------------------------",
            f"Total params:        {self.total_params / 1e6:.2f}M",
            f"Active params/tok:   {self.active_params / 1e6:.2f}M",
            f"Trainable params:    {self.trainable_params / 1e6:.2f}M",
            f"{mem_label} model memory:".ljust(21) + f"{self.param_memory_mb:.1f} MB",
            f"{mem_label} optimizer mem:".ljust(21) + f"{self.optimizer_memory_mb:.1f} MB",
            f"{mem_label} total memory:".ljust(21) + f"{self.total_memory_mb:.1f} MB",
            f"Steps/epoch:         {self.steps_per_epoch}" + (f" (x{self.n_gpus} GPU, DDP)" if self.n_gpus > 1 else ""),
            f"Epochs:              {self.epochs}",
            f"Total steps:         {self.total_steps}",
        ]
        if self.avg_step_time_sec is not None:
            lines.append(f"Avg step time:       {self.avg_step_time_sec * 1000:.1f} ms")
            lines.append(f"Est. total time:     {format_duration(self.estimated_total_time_sec)}")
            if self.single_gpu_benchmark:
                lines.append("  (benchmarked on 1 GPU; total time assumes real DDP scaling)")
        else:
            lines.append("Avg step time:       n/a")
        if self.attn_impl is not None:
            lines.append("")
            lines.append("Compute backends")
            lines.append("-----------------")
            lines.append(f"Attention:           {self.attn_impl}")
            lines.append(_backend_line("DeltaNet:", self.delta_rule_backend, slow_value="torch_fallback"))
            lines.append(_backend_line("Causal conv1d:", self.causal_conv1d_backend, slow_value="torch_fallback"))
        return "\n".join(lines)


def _backend_line(label: str, backend: str | None, slow_value: str) -> str:
    warning = "  <- pip install -e '.[fast-attn]' for the fused kernel" if backend == slow_value else ""
    return f"{label.ljust(21)}{backend}{warning}"


def training_summary(
    model,
    loader,
    epochs: int,
    step_fn=None,
    n_bench_steps: int = 5,
    num_experts_per_tok: int | None = None,
    num_local_experts: int | None = None,
) -> TrainingSummary:
    """Builds a TrainingSummary from a model and sized loader; pass step_fn to."""
    total_params, trainable_params = count_parameters(model)
    active_params = count_active_parameters(model, num_experts_per_tok, num_local_experts)
    param_memory_mb = estimate_param_memory_mb(total_params)
    optimizer_memory_mb = estimate_optimizer_memory_mb(trainable_params)

    steps_per_epoch = len(loader)
    total_steps = epochs * steps_per_epoch

    avg_step_time = benchmark_step_time(step_fn, n_steps=n_bench_steps) if step_fn is not None else None
    estimated_total_time = avg_step_time * total_steps if avg_step_time is not None else None

    return TrainingSummary(
        total_params=total_params,
        trainable_params=trainable_params,
        active_params=active_params,
        param_memory_mb=param_memory_mb,
        optimizer_memory_mb=optimizer_memory_mb,
        total_memory_mb=param_memory_mb + optimizer_memory_mb,
        steps_per_epoch=steps_per_epoch,
        epochs=epochs,
        total_steps=total_steps,
        avg_step_time_sec=avg_step_time,
        estimated_total_time_sec=estimated_total_time,
    )
