import functools
import random

import torch
import torch.nn.functional as F
from transformers import Trainer

from .modeling import KairosTopkRouter

# DFM schedulers (Gat et al., 2024): kappa_t is the clean-token probability at time t, with its derivative
OPTIMIZERS = ("adamw", "muon_hybrid")
MASK_SAMPLINGS = ("uniform", "stratified", "antithetic")
NOISE_KINDS = ("uniform", "mask")  # uniform: random byte; mask: an explicit <MASK> token
FLOW_PATHS = {"linear": (lambda t: t, lambda t: 1.0), "cubic": (lambda t: t**3, lambda t: 3 * t**2)}


def dfm_euler_step(x_t, logits, t: float, h: float, path: str = "linear"):
    # each position jumps to a posterior sample at rate kappa'(t) h / (1 - kappa(t)); 1 on the last step
    kappa, dkappa = FLOW_PATHS[path]
    rate = 1.0 if t + h >= 1.0 else min(1.0, dkappa(t) * h / (1.0 - kappa(t)))
    probs = torch.softmax(logits.float(), dim=-1)
    sample = torch.multinomial(probs.reshape(-1, probs.size(-1)), 1).view_as(x_t)
    return torch.where(torch.rand(x_t.shape, device=x_t.device) < rate, sample, x_t)


def dfm_sample(denoiser, x_init, steps: int, path: str = "linear"):
    x, h = x_init, 1.0 / steps
    for i in range(steps):
        x = dfm_euler_step(x, denoiser(x), i * h, h, path)
    return x


def update_moe_bias(model, update_rate: float) -> None:
    """Nudges every KairosTopkRouter's correction bias toward equal expert load."""
    inner = model.module if hasattr(model, "module") else model
    for module in inner.modules():
        if isinstance(module, KairosTopkRouter):
            module.update_bias(update_rate)


def collect_moe_aux_loss(model) -> torch.Tensor:
    """Sums the Switch-style load-balancing term across all routers; 0 if none ran."""
    inner = model.module if hasattr(model, "module") else model
    losses = [
        m.last_aux_loss for m in inner.modules() if isinstance(m, KairosTopkRouter) and m.last_aux_loss is not None
    ]
    if not losses:
        return torch.tensor(0.0)
    return torch.stack(losses).sum()


def make_optimizer(model, name, lr, weight_decay=0.01, betas=(0.9, 0.999)):
    """AdamW, or Muon on the 2D backbone matrices with AdamW on everything else (one optimizer object)."""
    fused = torch.cuda.is_available()
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas, fused=fused)
    if name != "muon_hybrid":
        raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {name!r}")
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    is_muon = lambda n, p: p.ndim == 2 and n.startswith("backbones") and "router" not in n
    muon = torch.optim.Muon(
        [p for n, p in named if is_muon(n, p)], lr=lr, weight_decay=weight_decay, adjust_lr_fn="match_rms_adamw"
    )
    rest = torch.optim.AdamW(
        [p for n, p in named if not is_muon(n, p)], lr=lr, weight_decay=weight_decay, betas=betas, fused=fused
    )
    return HybridOptimizer(muon, rest)


class HybridOptimizer(torch.optim.Optimizer):
    """Steps several optimizers as one; shares their param_groups so LR schedulers act on all of them."""

    def __init__(self, *optimizers):
        self.optimizers = optimizers
        super().__init__([{"params": [torch.zeros(1)], "lr": 0.0}], {})
        self.param_groups = [g for o in optimizers for g in o.param_groups]

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for o in self.optimizers:
            o.step()
        return loss

    def zero_grad(self, set_to_none=True):
        for o in self.optimizers:
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"optimizers": [o.state_dict() for o in self.optimizers]}

    def load_state_dict(self, state_dict):
        for o, sd in zip(self.optimizers, state_dict["optimizers"], strict=True):
            o.load_state_dict(sd)


def make_scheduler(optimizer, n_steps, warmup_frac=0.0):
    """Cosine decay over n_steps, with an optional linear warmup over the first warmup_frac of them."""
    if warmup_frac <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_steps)
    warm = max(1, int(n_steps * warmup_frac))
    sched = torch.optim.lr_scheduler
    return sched.SequentialLR(
        optimizer,
        [
            sched.LinearLR(optimizer, start_factor=1e-3, total_iters=warm),
            sched.CosineAnnealingLR(optimizer, T_max=max(1, n_steps - warm)),
        ],
        milestones=[warm],
    )


def sample_noise_time(batch, sampling, device):
    """t in (0, 1) per row: iid uniform, stratified (one draw per 1/B stratum) or antithetic (t, 1 - t) pairs."""
    if sampling not in MASK_SAMPLINGS:
        raise ValueError(f"sampling must be one of {MASK_SAMPLINGS}, got {sampling!r}")
    u = torch.rand(batch, device=device)
    if sampling == "uniform":
        return u
    if sampling == "stratified":
        return (torch.randperm(batch, device=device) + u) / batch
    half = batch // 2
    t = u.clone()
    t[half : 2 * half] = 1.0 - u[:half]
    return t[torch.randperm(batch, device=device)]


def make_diffusion_mask(x0, prompt_len, pad_mask=None, eps=1e-3, p_max=1.0, path="linear", sampling="uniform"):
    """Random per-token mask + per-row rate p for the masked-diffusion objective.

    p ~ U(eps, p_max). Full diffusion uses p_max=1.0 (rows can be up to 100% noised).
    A capped p_max (e.g. 0.3) gives a fixed-ish-rate MAE-style corruption instead.
    """
    # flow-matching path: p = 1 - kappa(t) with t ~ U(0, 1); "linear" is exactly p ~ U(0, 1)
    t = sample_noise_time(x0.size(0), sampling, x0.device)
    p = (1.0 - FLOW_PATHS[path][0](t)).clamp(eps, p_max)
    p = p[:, None].expand_as(x0)
    noise_mask = torch.rand(x0.shape, device=x0.device) < p
    for i in range(x0.size(0)):
        noise_mask[i, : prompt_len[i]] = False
    if pad_mask is not None:
        noise_mask &= pad_mask.bool()  # never noise/score padding
    return noise_mask, p


@functools.lru_cache(maxsize=1)
def _mask_token_id() -> int:
    from kairos.tokenizer import KairosTokenizer

    return KairosTokenizer().convert_tokens_to_ids("<MASK>")


def compute_masked_diffusion_losses(
    model,
    x0,
    noise_mask,
    p,
    modality_ids=None,
    family_ids=None,
    cache_params=None,
    reweight=True,
    self_conditioning_prob=0.0,
    reweight_clip=None,
    noise_kind="uniform",
):
    """Noises ``x0`` on ``noise_mask``. With self_conditioning_prob>0, warms up with a no-grad
    pass and feeds its detached logits back in, matching generate()'s inference-time usage."""
    inner = model.module if hasattr(model, "module") else model
    xt = x0.clone()
    if noise_kind == "mask":
        xt[noise_mask] = _mask_token_id()
    else:
        noise = torch.randint_like(x0, inner.lm_head.vocab_size)
        xt[noise_mask] = noise[noise_mask]

    xt_family, octet_targets = None, None
    family_embed = inner.embedding.family_embed
    if family_ids is not None and family_embed is not None:
        xt_family = family_ids.clone()
        if noise_kind == "mask":
            xt_family[noise_mask] = 0
        else:
            noise_family = torch.randint_like(family_ids, family_embed.num_embeddings)
            xt_family[noise_mask] = noise_family[noise_mask]
        octet_targets = family_ids[noise_mask]

    self_cond = None
    if self_conditioning_prob > 0 and random.random() < self_conditioning_prob:
        with torch.no_grad():
            warm_out = model(
                decoder_input_ids=xt,
                modality_ids=modality_ids,
                family_ids=xt_family,
                logits_mask=noise_mask,
            )
        vocab_size = inner.lm_head.vocab_size
        self_cond = torch.zeros(*x0.shape, vocab_size, device=x0.device, dtype=warm_out.logits.dtype)
        self_cond[noise_mask] = warm_out.logits.detach()

    # logits_mask: only project noised positions - lm_head cost scales with vocab_size
    out = model(
        decoder_input_ids=xt,
        modality_ids=modality_ids,
        family_ids=xt_family,
        self_conditioning_logits=self_cond,
        cache_params=cache_params,
        logits_mask=noise_mask,
    )
    per_token_loss = F.cross_entropy(out.logits, x0[noise_mask], reduction="none")
    # reweight is a continuous blend factor in [0, 1], not just a bool: alpha=1.0 -> full 1/p
    # reweight (original behaviour of reweight=True), alpha=0.0 -> plain CE (reweight=False).
    # bool True/False still work unchanged since Python bools are ints (True==1.0, False==0.0);
    # intermediate floats interpolate smoothly, which is what lets the MAE->diffusion transition
    # ramp the loss weighting instead of switching it instantly. See anneal_mask_schedule().
    alpha = float(reweight)
    if alpha:
        weight = 1.0 + alpha * (1.0 / p[noise_mask] - 1.0)
        if reweight_clip is not None:
            weight = weight.clamp(max=reweight_clip)  # bounds gradient variance from rare low-p rows
        per_token_loss = per_token_loss * weight
    return per_token_loss, out.logits, out.octet_logits, octet_targets


def anneal_mask_schedule(step: int, anneal_steps: int, start: float, end: float) -> float:
    """Linear ramp from `start` at step 0 to `end` at step >= anneal_steps. anneal_steps <= 0
    means no ramp: returns `end` immediately (the original hard-switch behaviour)."""
    if anneal_steps <= 0:
        return end
    t = min(1.0, max(0.0, step / anneal_steps))
    return start + t * (end - start)


def stage_mask_schedule(
    global_step: int,
    mae_steps: int,
    transition_steps: int,
    mae_p_max: float,
    mae_reweight: float,
    target_p_max: float,
    target_reweight: float,
) -> tuple[float, float]:
    """(mask_p_max, mask_reweight) for the unified MAE -> transition -> diffusion curriculum, as
    a pure function of `global_step` — this is what makes resuming from a checkpoint "just work"
    without any special-casing: the regime only ever depends on the (persisted) global_step, not
    on which stage/pipeline object happened to run it.

    - step < mae_steps: flat at (mae_p_max, mae_reweight) — MAE stage.
    - mae_steps <= step < mae_steps + transition_steps: linear ramp to (target_p_max,
      target_reweight) — transition stage. transition_steps<=0 skips straight to the target
      right after the MAE stage (no ramp).
    - step >= mae_steps + transition_steps: flat at (target_p_max, target_reweight) — diffusion
      stage.
    """
    if global_step < mae_steps:
        return mae_p_max, float(mae_reweight)
    t_step = global_step - mae_steps
    p_max = anneal_mask_schedule(t_step, transition_steps, mae_p_max, target_p_max)
    reweight = anneal_mask_schedule(t_step, transition_steps, float(mae_reweight), float(target_reweight))
    return p_max, reweight


def stage_name_at(global_step: int, mae_steps: int, transition_steps: int) -> str:
    """Names the curriculum stage `stage_mask_schedule` is in at `global_step`: mae/transition/diffusion."""
    if global_step < mae_steps:
        return "mae"
    if global_step < mae_steps + transition_steps:
        return "transition"
    return "diffusion"


class KairosDiffusionTrainer(Trainer):
    """Masked-diffusion loss: mask a random fraction of non-prompt tokens with noise and."""

    last_loss_diagnostics: dict | None = None
    mask_eps: float = 1e-3  # floor of p ~ U(eps, p_max); CE/p makes rare low-p rows dominate
    mask_p_max: float = 1.0  # ceiling of p; 1.0 = full diffusion, cap for MAE-style corruption
    mask_sampling: str = "uniform"  # how t is drawn per batch: uniform, stratified or antithetic
    mask_path: str = "linear"  # DFM scheduler for p; with mask_reweight=0 the loss is the DFM posterior CE
    mask_reweight: bool = True  # divide CE by p; False for plain CE
    mask_reweight_clip: float | None = 3.0  # caps 1/p weight; bounds variance from rare low-p rows
    octet_loss_weight: float = 1.0  # weight of the octet-family loss
    # train-time self-conditioning rate; keep >0 so generate()'s usage isn't out-of-distribution.
    self_conditioning_prob: float = 0.5
    noise_kind: str = "uniform"  # uniform or mask, see NOISE_KINDS
    moe_aux_loss_weight: float = 0.0  # classic Switch-style load-balancing loss weight; 0 disables

    def compute_loss(self, model, inputs, return_outputs=False, cache_params=None):
        x0 = inputs["input_ids"]
        prompt_len = inputs["prompt_len"]
        modality_ids = inputs.get("modality_ids")
        family_ids = inputs.get("octet_family_ids")
        pad_mask = inputs.get("mask")

        noise_mask, p = make_diffusion_mask(
            x0,
            prompt_len,
            pad_mask,
            eps=self.mask_eps,
            p_max=self.mask_p_max,
            path=self.mask_path,
            sampling=self.mask_sampling,
        )
        if not noise_mask.any():
            # exceedingly rare: short sequence + low mask ratio
            eligible = pad_mask.bool() if pad_mask is not None else torch.ones_like(noise_mask)
            for i in range(x0.size(0)):
                row_idx = eligible[i].nonzero(as_tuple=True)[0]
                if len(row_idx) > 0:
                    noise_mask[i, row_idx[0]] = True

        per_token_loss, logits, octet_logits, octet_targets = compute_masked_diffusion_losses(
            model,
            x0,
            noise_mask,
            p,
            modality_ids,
            family_ids,
            cache_params,
            reweight=self.mask_reweight,
            self_conditioning_prob=self.self_conditioning_prob,
            reweight_clip=self.mask_reweight_clip,
            noise_kind=self.noise_kind,
        )
        loss = per_token_loss.mean()
        if octet_logits is not None and octet_targets is not None:
            loss = loss + self.octet_loss_weight * F.cross_entropy(octet_logits, octet_targets)
        if self.moe_aux_loss_weight:
            loss = loss + self.moe_aux_loss_weight * collect_moe_aux_loss(model)

        if not torch.isfinite(loss):
            # capture context here (access to logits/inputs)
            self.last_loss_diagnostics = self._build_nan_diagnostics(x0, modality_ids, pad_mask, prompt_len, logits)

        return loss

    @staticmethod
    def _build_nan_diagnostics(x0, modality_ids, pad_mask, prompt_len, logits) -> dict:
        diag = {
            "batch_size": x0.size(0),
            "seq_len": x0.size(1),
            "prompt_len_min": int(prompt_len.min()),
            "prompt_len_max": int(prompt_len.max()),
            "logits_nan_frac": float(torch.isnan(logits).float().mean()),
            "logits_inf_frac": float(torch.isinf(logits).float().mean()),
            "logits_absmax": float(logits.detach().abs().amax()) if torch.isfinite(logits).any() else float("nan"),
        }
        if modality_ids is not None:
            values, counts = modality_ids.unique(return_counts=True)
            diag["modality_histogram"] = dict(zip(values.tolist(), counts.tolist()))
        if pad_mask is not None:
            diag["pad_frac"] = float(1 - pad_mask.float().mean())
        return diag
