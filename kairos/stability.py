"""Guards that keep one bad batch, one bad gradient or one overflowing cache from derailing a whole run."""

from __future__ import annotations

import warnings

import torch
import torch.distributed as dist

_CACHE_ABS_MAX = 1e3  # bound on committed recurrent states, far above their normal magnitude (~30)


def cache_is_finite(cache) -> bool:
    """True unless a carried memory-gate cache holds NaN/Inf; None counts as finite."""
    if cache is None:
        return True
    for scale_cache in cache.caches:
        tensors = [*scale_cache.ssm_caches, *scale_cache.conv_caches]
        tensors.extend(scale_cache._key_cache.values())
        tensors.extend(scale_cache._value_cache.values())
        if any(t is not None and not torch.isfinite(t).all() for t in tensors):
            return False
    return True


def sanitize_cache(cache) -> None:
    """Detach and bound every recurrent tensor so one bad step cannot poison later batches."""
    for scale_cache in cache.caches:
        containers = (
            scale_cache.ssm_caches,
            scale_cache.conv_caches,
            scale_cache._key_cache,
            scale_cache._value_cache,
        )
        for container in containers:
            items = enumerate(container) if isinstance(container, list) else container.items()
            for idx, s in list(items):
                if s is not None:
                    container[idx] = torch.nan_to_num(s.detach(), nan=0.0, posinf=0.0, neginf=0.0).clamp(
                        -_CACHE_ABS_MAX, _CACHE_ABS_MAX
                    )


def optimizer_step(loss, *, scaler, optimizer, scheduler, parameters, grad_clip, on_update=None) -> bool:
    """AMP backward + grad clip + step; returns False when the gradient norm was non-finite."""
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=grad_clip)
    if not bool(torch.isfinite(grad_norm)):
        # never apply NaN/Inf gradients: one such step corrupts the weights permanently
        optimizer.zero_grad(set_to_none=True)
        scaler.update()
        return False
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()
    if on_update is not None:
        on_update()
    return True


def step_consensus(applied: bool, device) -> bool:
    """Makes every DDP rank take the same optimizer decision; divergent weights break the run."""
    if not dist.is_initialized() or dist.get_world_size() < 2:
        return applied
    flag = torch.tensor(float(applied), device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


class NonFinitePolicy:
    """Counts non-finite steps so an aborting run still says exactly which batch broke it."""

    def __init__(self, max_consecutive_nan: int = 50) -> None:
        self.max_consecutive_nan = max_consecutive_nan
        self.log: list[dict] = []
        self.skips = 0
        self.consecutive = 0
        self.last_batch = None
        self.last_cache = None

    def record(self, step: int, loss_val: float, batch, cache, diag=None, cache_nonfinite=False) -> dict:
        """Logs one skipped batch, remembers its inputs and returns the entry to log."""
        info = {**(diag or {})}
        if cache_nonfinite:
            info["cache_nonfinite"] = True
        self.log.append({"step": step, "loss": loss_val, **info})
        self.skips += 1
        self.consecutive += 1
        self.last_batch = batch
        self.last_cache = cache.clone() if cache is not None else None
        return self.log[-1]

    def applied(self) -> None:
        """Resets the consecutive counter once a real optimizer step went through."""
        self.consecutive = 0

    def stuck(self, step: int, source=None) -> str | None:
        """Abort message when too many batches in a row were non-finite, else None."""
        if self.consecutive < self.max_consecutive_nan:
            return None
        diag = self.log[-1] if self.log else {"loss": float("nan")}
        extra = f" First non-finite module: {source}." if source is not None else ""
        return (
            f"{self.consecutive} consecutive non-finite batches at step {step} — training is not converging, "
            f"aborting instead of looping silently. Last diagnostics: {diag}.{extra} Full history in pipe.nan_log."
        )


def warn_skipped(step: int, loss_val: float, entry: dict) -> None:
    """Tells the user a batch was dropped without stopping the run."""
    warnings.warn(
        f"non-finite loss ({loss_val}) at step {step}, skipping batch "
        f"(diagnostics: {entry}); see pipe.nan_log for the full list",
        stacklevel=2,
    )