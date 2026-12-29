"""Config-file-driven CLI: `kairos train|overfit|evaluate|generate config.yaml`."""

from __future__ import annotations

import json
import re
from importlib.resources import files
from pathlib import Path
from typing import Annotated

import typer

from .diagnostics import REGIMES
from .diagnostics import format_report as _format_moe_report
from .diagnostics import run as _run_moe_bias_check
from .hf_data import load_hf_examples
from .modeling import KairosConfig
from .pipeline import DataConfig, KairosMultimodalPipeline, TrainConfig
from .runners import evaluate_and_log, overfit_with_progress, run_generation_demo, train_with_progress
from .tokenizer import KairosTokenizer

app = typer.Typer(add_completion=False, help="Launch KairosFM training/eval/generation from a config file.")


def _load_raw_config(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml"):
        import yaml

        return yaml.safe_load(text) or {}
    return json.loads(text)


def _apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """Applies `section.key=value` overrides (e.g. `train.lr=1e-4`) onto a loaded config dict."""
    stages = ("mae_epochs", "transition_epochs", "diffusion_epochs")
    raw_total = sum(int((cfg.get("train") or {}).get(k, 0) or 0) for k in stages)
    explicit = {raw.partition("=")[0] for raw in overrides}
    for raw in overrides:
        path, _, value = raw.partition("=")
        section, _, key = path.partition(".")
        cfg.setdefault(section, {})[key] = json.loads(value) if _looks_like_json(value) else value
    # collapsing the curriculum to diffusion alone keeps the config's total epochs (4 in pretrain_real.yaml),
    # so both curricula see the same steps and eval points; an explicit diffusion_epochs/epochs override still wins.
    train = cfg.get("train") or {}
    if (
        raw_total > 0
        and train.get("mae_epochs") == 0
        and train.get("transition_epochs") == 0
        and not ({"train.diffusion_epochs", "train.epochs"} & explicit)
    ):
        train["diffusion_epochs"] = raw_total
    return cfg


def _looks_like_json(value: str) -> bool:
    """True for JSON scalars (3, 1.5, 3e-4, true, null) and JSON lists/objects; plain strings stay strings."""
    try:
        json.loads(value)
    except ValueError:
        return False
    return not value.startswith('"')


def _model_kwargs(model: dict) -> dict:
    """Int-keys `modality_scales` (JSON/YAML strings) and defaults `vocab_size` to the tokenizer's."""
    model = dict(model)
    if "modality_scales" in model:
        model["modality_scales"] = {int(k): v for k, v in model["modality_scales"].items()}
    model.setdefault("vocab_size", len(KairosTokenizer()))
    return model


def _data_configs(cfg: dict) -> tuple[DataConfig, DataConfig | None]:
    """Builds (train, eval) DataConfig, filling examples from the optional `hf_data` section."""
    data = dict(cfg.get("data", {}))
    eval_cfg = cfg.get("eval_data")
    if cfg.get("hf_data"):
        train_ex, eval_ex = load_hf_examples(cfg["hf_data"])
        eval_base = {k: v for k, v in data.items() if k != "pack"}
        if train_ex:
            data.update(multimodal_examples=train_ex, text_examples=[])
        if eval_ex:
            eval_cfg = {**eval_base, "multimodal_examples": eval_ex, "shuffle": False, "drop_last": False}
    return DataConfig(**data), DataConfig(**eval_cfg) if eval_cfg else None


_RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _apply_run_name(cfg: dict, name: str) -> dict:
    """Points train.run_dir and train.hub_subfolder at `name`, a sibling of the configured run_dir."""
    train = cfg.setdefault("train", {})
    default = TrainConfig.__dataclass_fields__["run_dir"].default
    train["run_dir"] = str(Path(train.get("run_dir", default)).parent / name)
    train["hub_subfolder"] = name
    return cfg


def build_pipeline(
    config: Path, overrides: list[str] | None = None, run_name: str | None = None
) -> KairosMultimodalPipeline:
    """Loads a YAML/JSON config file, applies overrides and run name, builds and returns a ready pipeline."""
    cfg = _apply_overrides(_load_raw_config(config), overrides or [])
    if run_name:
        cfg = _apply_run_name(cfg, run_name)
    model_config = KairosConfig(**_model_kwargs(cfg.get("model", {})))
    data_config, eval_data_config = _data_configs(cfg)
    train_config = TrainConfig(**cfg.get("train", {}))
    return KairosMultimodalPipeline.from_configs(model_config, data_config, train_config, eval_data_config)


def _bundled_configs() -> dict[str, Path]:
    return {
        f.name.rsplit(".", 1)[0]: Path(str(f))
        for f in (files("kairos") / "configs").iterdir()
        if f.name.endswith(".yaml")
    }


def _resolve_config(value: str) -> Path:
    """Returns the file at `value`, else the bundled config of that name (`minimal`, `pretrain`)."""
    if Path(value).is_file():
        return Path(value)
    bundled = _bundled_configs()
    name = value.removesuffix(".yaml")
    if name in bundled:
        return bundled[name]
    raise typer.BadParameter(f"{value!r} is not a file nor a bundled config ({', '.join(sorted(bundled))})")


ConfigArg = Annotated[
    Path,
    typer.Argument(
        parser=_resolve_config, metavar="CONFIG", help="Config file (YAML/JSON) or bundled name (minimal, pretrain)."
    ),
]
OverrideOpt = Annotated[list[str], typer.Option("--set", help="Override e.g. --set train.lr=1e-4 (repeatable).")]


@app.command()
def train(
    config: ConfigArg,
    force_restart: Annotated[bool, typer.Option(help="Ignore any existing checkpoint in run_dir.")] = False,
    set_: OverrideOpt = None,
) -> None:
    """Runs a full training loop, resuming from run_dir/last.pt unless --force-restart is set."""
    pipe = build_pipeline(config, set_ or [])
    train_with_progress(pipe, force_restart=force_restart, mo=None)


@app.command()
def pretrain(
    config: ConfigArg,
    force_restart: Annotated[bool, typer.Option(help="Ignore any existing checkpoint in run_dir.")] = False,
    push: Annotated[bool, typer.Option(help="Push the full model to train.hub_repo_id when training ends.")] = True,
    name: Annotated[
        str | None, typer.Option(help="Run name: checkpoints/<name> locally, <name>/ in the Hub repo.")
    ] = None,
    set_: OverrideOpt = None,
) -> None:
    """One-shot pretraining: loads the config's data (HF included), trains, then pushes the model to the Hub."""
    if name and not _RUN_NAME.match(name):
        raise typer.BadParameter("use letters, digits, '.', '_' or '-' only", param_hint="--name")
    pipe = build_pipeline(config, set_ or [], run_name=name)
    train_with_progress(pipe, force_restart=force_restart, mo=None)
    repo = pipe.train_config.hub_repo_id
    if push and repo:
        pipe.push_to_hub(repo, private=pipe.train_config.hub_private)
        typer.echo(f"pushed to https://huggingface.co/{repo}")


@app.command("init-config")
def init_config(
    name: Annotated[str, typer.Argument(help="Bundled config name (minimal, pretrain).")],
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Write to this file instead of stdout.")] = None,
) -> None:
    """Prints (or saves with -o) a bundled config so you can edit it and pass the file to `kairos pretrain`."""
    text = _resolve_config(name).read_text(encoding="utf-8")
    if output is None:
        typer.echo(text, nl=False)
    else:
        output.write_text(text, encoding="utf-8")
        typer.echo(f"wrote {output}")


@app.command()
def overfit(
    config: ConfigArg,
    n_examples: Annotated[int, typer.Option(help="Number of examples in the tiny memorization subset.")] = 16,
    steps: Annotated[int, typer.Option(help="Number of optimizer steps to run.")] = 200,
    log_every: Annotated[int, typer.Option(help="Print the running loss every N steps (0 disables).")] = 20,
    mask_p_max: Annotated[float | None, typer.Option(help="Fix p_max; skips the MAE/transition curriculum.")] = None,
    mask_reweight: Annotated[
        bool | None, typer.Option("--mask-reweight/--no-mask-reweight", help="Fix mask_reweight, paired with p_max.")
    ] = None,
    seed: Annotated[int, typer.Option(help="RNG seed for init, masking and step order.")] = 0,
    heldout: Annotated[int, typer.Option(help="Extra unseen examples for a held-out reference CE (0 disables).")] = 0,
    lr: Annotated[float, typer.Option(help="Peak learning rate of the overfit optimizer.")] = 1e-3,
    save_curve: Annotated[Path | None, typer.Option(help="Write the per-step training loss as JSON.")] = None,
    checkpoint: Annotated[
        Path | None, typer.Option(help="Save the run there every 50 steps and resume from it if it exists.")
    ] = None,
    set_: OverrideOpt = None,
) -> None:
    """Runs pipe.overfit_test() to sanity-check that the model can memorize a tiny subset."""
    import torch

    torch.manual_seed(seed)  # model init; overfit_test re-seeds step order and masking
    pipe = build_pipeline(config, set_ or [])
    logs = overfit_with_progress(
        pipe,
        n_examples=n_examples,
        steps=steps,
        log_every=log_every,
        mo=None,
        mask_p_max=mask_p_max,
        mask_reweight=mask_reweight,
        seed=seed,
        heldout=heldout,
        lr=lr,
        checkpoint=checkpoint,
    )
    if save_curve is not None and logs:
        save_curve.write_text(json.dumps([row["loss"] for row in logs]))


@app.command()
def evaluate(config: ConfigArg, set_: OverrideOpt = None) -> None:
    """Runs one evaluation pass over the config's eval_data section and prints the average loss."""
    pipe = build_pipeline(config, set_ or [])
    if pipe.eval_data_config is None:
        raise typer.BadParameter("config file has no `eval_data` section to evaluate against")
    evaluate_and_log(pipe, pipe.eval_data_config)


@app.command()
def generate(
    config: ConfigArg,
    prompt_tokens: Annotated[int, typer.Option(help="Tokens kept as the prompt before generating.")] = 32,
    max_new_tokens: Annotated[int, typer.Option(help="Tokens to generate after the prompt.")] = 64,
    denoising_steps: Annotated[int, typer.Option(help="Max diffusion denoising steps.")] = 16,
    entropy_bound: Annotated[float, typer.Option(help="Entropy-bound sampler threshold.")] = 0.5,
    t_min: Annotated[float, typer.Option(help="Lower diffusion time bound.")] = 0.05,
    t_max: Annotated[float, typer.Option(help="Upper diffusion time bound.")] = 1.0,
    seed: Annotated[int, typer.Option(help="Base RNG seed; offset per example internally.")] = 0,
    n_examples: Annotated[int, typer.Option(help="Number of prompts to run the smoke test on.")] = 3,
    set_: OverrideOpt = None,
) -> None:
    """Runs a diffusion-generation smoke test on examples drawn from the config's data section."""
    pipe = build_pipeline(config, set_ or [])
    examples = pipe.eval_data_config.multimodal_examples if pipe.eval_data_config else None
    examples = examples or pipe.data_config.multimodal_examples or pipe.data_config.text_examples or []
    run_generation_demo(
        pipe,
        pipe.tokenizer,
        examples,
        examples,
        prompt_tokens,
        max_new_tokens,
        denoising_steps,
        entropy_bound,
        t_min,
        t_max,
        seed,
        n_examples,
    )


@app.command("moe-bias-check")
def moe_bias_check(
    regime: Annotated[str, typer.Argument(help=f"One of: {', '.join(REGIMES)}.")],
    rate: Annotated[float, typer.Option(help="moe_bias_update_rate to test; 0 disables the bias update.")],
    eps: Annotated[float, typer.Option(help="mask_eps floor.")] = 1e-3,
    clip: Annotated[float, typer.Option(help="mask_reweight_clip.")] = 10.0,
    steps: Annotated[int, typer.Option(help="Overfit-test steps to run.")] = 200,
    seed: Annotated[int, typer.Option(help="RNG seed.")] = 0,
) -> None:
    """A/B-checks whether moe_bias_update_rate helps a tiny top-1 MoE overfit-test converge."""
    if regime not in REGIMES:
        raise typer.BadParameter(f"regime must be one of: {', '.join(REGIMES)}")
    losses, usage = _run_moe_bias_check(regime, rate, mask_eps=eps, mask_reweight_clip=clip, steps=steps, seed=seed)
    typer.echo(_format_moe_report(losses, usage))


if __name__ == "__main__":
    app()
