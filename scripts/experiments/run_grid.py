"""Runs any experiment of `configs/experiments.yaml` (or of another file with the same layout).

Usage: python scripts/experiments/run_grid.py NAME... [--spec FILE] [--dry-run] [--report]
One JSON per run in docs/experiments/results/grid/NAME/, with its resolved configuration and the loss of every step.
A run is skipped when its file matches the configuration it would use now, so editing a YAML reruns what it changes.
Interrupted runs resume from .work/.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import pickle
import re
import statistics
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "experiments")]
SPEC = ROOT / "configs" / "experiments.yaml"
OUT = ROOT / "docs" / "experiments" / "results" / "grid"
THRESHOLDS = (1.0, 0.5, 0.1, 0.05, 0.01)


def load_spec(path: Path = SPEC) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def assign(config: dict, dotted: str, value) -> None:
    *parents, key = dotted.split(".")
    for name in parents:
        config = config.setdefault(name, {})
    config[key] = value


RUN_KEYS = {"steps", "passes", "n_examples", "heldout", "curriculum"}
ROW_KEYS = {"members", "modality", "factor", "per_modality", "unseen", "copies", "crop", "coarsest"}


def check_keys(run: dict, changed: list[str]) -> None:
    """Refuses a misspelled setting: the model config would accept it silently and train an unchanged model."""
    import inspect

    from kairos.modeling import KairosConfig

    known = (
        set(inspect.signature(KairosConfig.__init__).parameters)
        | set(KairosConfig().to_dict())
        | {"tie_word_embeddings"}
    )
    known |= set(re.findall(r'kwargs\.(?:get|pop)\(\s*"(\w+)"', inspect.getsource(KairosConfig.__init__)))
    unknown = [key for key in changed if key.startswith("model.") and key.split(".")[1] not in known]
    unknown += [f"run.{key}" for key in run["run"] if key not in RUN_KEYS]
    unknown += [f"rows.{key}" for key in run["rows"] if key not in ROW_KEYS]
    if unknown:
        raise SystemExit(f"unknown settings in the experiment file: {unknown}")


def expand(spec: dict, name: str, chosen: dict | None = None) -> list[dict]:
    """The runs of experiment `name`: variants x grid points x seeds, each with its full configuration."""
    experiment = {**spec["defaults"], **spec["experiments"][name]}
    real = experiment.get("engine") == "dataset"  # real rows through learning_curves instead of `kairos overfit`
    base = yaml.safe_load((ROOT / "configs" / spec["base"]).read_text(encoding="utf-8"))
    runs = []
    for label, variant in experiment.get("variants", {"default": {}}).items():
        grid = {**experiment.get("grid", {}), **variant.get("grid", {})}
        points = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
        template = variant.get("template", experiment["template"])
        folder = ROOT / "configs" if real else ROOT / "configs" / "ablations"
        template = spec["base"] if real else f"{template}.yaml"
        config = yaml.safe_load((folder / template).read_text(encoding="utf-8"))
        for key in spec["inherit"]:
            section, field = key.split(".")
            if field in base.get(section, {}):
                assign(config, key, base[section][field])
        for key, value in {**experiment.get("set", {}), **variant.get("set", {})}.items():
            assign(config, key, value)
        protocol = {**spec["defaults"]["run"], **experiment.get("run", {}), **variant.get("run", {})}
        for point in points:
            # `run.*` keys change the protocol, `rows.*` the rows that are read, anything else the configuration
            resolved = {"config": copy.deepcopy(config), "run": dict(protocol)}
            resolved["rows"] = {**experiment.get("rows", {}), **variant.get("rows", {})}
            for key, value in {**point, **(chosen or {}).get(label, {})}.items():
                section, _, rest = key.partition(".")
                if section in ("run", "rows"):
                    assign(resolved[section], rest, value)
                else:
                    assign(resolved["config"], key, value)
            check_keys(resolved, [*experiment.get("set", {}), *variant.get("set", {}), *point])
            for seed in experiment["seeds"]:
                content = {**resolved, "seed": seed}
                digest = hashlib.sha1(json.dumps(content, sort_keys=True).encode()).hexdigest()[:10]
                tag = "".join(f"_{k.split('.')[-1]}{v}" for k, v in point.items())
                runs.append({"name": f"{label}{tag}_s{seed}", "variant": label, "point": point, "hash": digest,
                             **content})  # fmt: skip
    return runs


def path_of(name: str, run: dict) -> Path:
    return OUT / name / f"{run['name']}.json"


def done(name: str, run: dict) -> dict | None:
    path = path_of(name, run)
    record = json.loads(path.read_text()) if path.exists() else {}
    return record if record.get("hash") == run["hash"] else None


def selected(spec: dict, name: str) -> dict | None:
    """Per-variant settings picked from a finished source experiment (`select`); None until it is complete."""
    rule = spec["experiments"][name].get("select")
    if not rule:
        return {}
    records = [done(rule["from"], run) for run in expand(spec, rule["from"])]
    if not all(records):
        return None
    scores: dict[str, dict] = {}
    for record in records:
        scores.setdefault(record["variant"], {}).setdefault(record["point"][rule["key"]], []).append(record["ref_ce"])
    best = {label: min(values, key=lambda v: statistics.mean(values[v])) for label, values in scores.items()}
    alias = rule.get("alias", {})
    labels = spec["experiments"][name]["variants"]
    return {label: {rule["key"]: best[alias.get(label, label)]} for label in labels}


def command(run: dict, config: Path, curve: Path, checkpoint: Path) -> list[str]:
    """`kairos overfit` ignores `train.lr` and friends: pass them as flags, from the resolved YAML."""
    train, protocol = run["config"]["train"], run["run"]
    cmd = [sys.executable, "-m", "kairos.cli", "overfit", str(config), "--log-every", "0", "--seed", str(run["seed"])]
    cmd += ["--steps", str(protocol["steps"]), "--n-examples", str(protocol["n_examples"])]
    cmd += ["--heldout", str(protocol["heldout"]), "--lr", str(train["lr"])]
    if not protocol.get("curriculum"):
        cmd += ["--mask-p-max", str(train["mask_p_max"])]
        cmd.append("--mask-reweight" if train["mask_reweight"] else "--no-mask-reweight")
    return [*cmd, "--save-curve", str(curve), "--checkpoint", str(checkpoint)]


def prepare_rows(run: dict, work: Path, loaded: dict) -> None:
    """Writes the run's training and unseen rows where `learning_curves` reads them (rows.pkl).

    `rows`: `members` [[modality, factor], ...] or `modality`/`factor` or neither (every modality); `per_modality`
    rows each (`unseen` unseen rows); `copies` of each; `crop` to that many modality tokens (`coarsest`: those of the full row at
    `coarsest`). The unseen row is the one after the first 8, or after the training rows when there are more.
    """
    import check_pretraining_readiness as rd
    import modality_scale_grid as scale_grid
    from exploration.measures import crop_row, modality_tokens

    from kairos.hf_data import load_hf_examples
    from kairos.tokenizer import KairosTokenizer

    cache = work / "rows.pkl"
    if cache.exists():
        return
    rows, tokenizer = run["rows"], KairosTokenizer()
    if "groups" not in loaded:
        loaded["groups"] = rd.group_by_modality(load_hf_examples(run["config"]["hf_data"])[0])
    groups = loaded["groups"]
    members = rows.get("members") or (
        [[rows["modality"], rows.get("factor")]] if "modality" in rows else [[m, None] for m in groups]
    )
    count, seen = rows.get("per_modality", 1), {}
    train, held = [], []
    for modality, factor in members:
        first = seen.get(modality, 0)
        seen[modality] = first + count
        unseen = max(8, count) + first
        picked = [groups[modality][first : first + count], groups[modality][unseen : unseen + rows.get("unseen", 1)]]
        if target := rows.get("crop"):
            if target == "coarsest":
                target = modality_tokens(picked[0][0], modality, rows.get("coarsest"), tokenizer)
            if modality == "video_caption":
                picked = [scale_grid.crop_all(x, modality, factor, target, tokenizer) for x in picked]
            else:
                picked = [[crop_row(r, modality, factor, target, tokenizer)[0] for r in x] for x in picked]
        train += picked[0] * rows.get("copies", 1)
        held += picked[1]
    cache.write_bytes(pickle.dumps((train, held)))


def execute_dataset(run: dict, work: Path, config: Path, loaded: dict) -> dict:
    """One run of the `dataset` engine: the loop of `learning_curves`, every setting taken from the resolved YAML."""
    import check_pretraining_readiness as rd
    import learning_curves as lc

    prepare_rows(run, work, loaded)
    rows, train, protocol = run["rows"], run["config"]["train"], run["run"]
    given = dict(rows.get("members") or []) | ({rows["modality"]: rows.get("factor")} if "modality" in rows else {})
    factors = {**rd.REAL_SCALE_FACTORS, **{m: f for m, f in given.items() if f}}
    batch = run["config"]["data"].get("batch_size", 1)
    steps = protocol.get("steps")
    if "passes" in protocol:  # the same number of passes over the windows, whatever their number
        train_rows, held_rows = pickle.loads((work / "rows.pkl").read_bytes())
        pipe = rd.build_pipeline_from_config(
            train_rows, held_rows, batch, factors, str(work / "count"), train["lr"], False, str(config)
        )
        pipe.build()
        steps = protocol["passes"] * len(pipe.dataset) // batch
    result = lc.run(
        argparse.Namespace(
            command="run", source="hf", spec=str(config), config=str(config), rows=1, steps=steps, batch_size=batch,
            lr=train["lr"], seed=run["seed"], eval_every=max(1, steps // 20), eval_batches=40, ckpt_every=50,
            budget_s=1e12, stop_after=None, work=str(work), out=str(work / "result.json"), data=None, modality=None,
            scale_factors=json.dumps(factors), mask_p_max=train["mask_p_max"],
            mask_reweight=train["mask_reweight"], mask_path=train.get("mask_path"),
            mask_sampling=train.get("mask_sampling"),
        )
    )  # fmt: skip
    last = result["log"][-1]["ce"]
    return {
        "steps": steps,
        "ref_ce": last["train"]["all"],
        "heldout_ce": last["heldout"]["all"],
        "ce_by_modality": last["train"]["by_modality"],
        "unigram_floor": result["unigram_floor"],
        "log": result["log"],
        "step_loss": result["step_loss"],
    }


def record_of(run: dict, values: dict) -> dict:
    losses = values["step_loss"]
    record = {key: run[key] for key in ("name", "variant", "point", "seed", "hash", "run", "rows", "config")}
    record.update(values)
    record["min_loss"] = min(losses)
    record["first_step_below"] = {str(t): next((i for i, x in enumerate(losses, 1) if x < t), None) for t in THRESHOLDS}
    return record


def write(name: str, run: dict, values: dict) -> None:
    path = path_of(name, run)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record_of(run, values)))
    print(f"{name}/{run['name']} done", flush=True)


def execute(name: str, run: dict, real: bool, loaded: dict) -> None:
    work = ROOT / ".work" / "grid" / name / f"{run['name']}_{run['hash']}"
    work.mkdir(parents=True, exist_ok=True)
    stem = "run"
    config, curve = work / f"{stem}.yaml", work / f"{stem}.curve.json"
    config.write_text(yaml.safe_dump(run["config"]))
    if real:
        write(name, run, execute_dataset(run, work, config, loaded))
        return
    from run_convergence_experiments import parse_output

    out = subprocess.run(command(run, config, curve, work / f"{stem}.pt"), cwd=ROOT, capture_output=True, text=True,
                         check=False)  # fmt: skip
    if out.returncode:
        print(f"{name}/{run['name']} FAILED:\n{out.stderr[-1500:]}", flush=True)
        return
    write(name, run, {**parse_output(out.stdout + out.stderr), "step_loss": json.loads(curve.read_text())})


def report(spec: dict, name: str) -> str:
    """One line per variant and grid point, over the finished seeds."""

    def cell(values: list) -> str:
        values = [v for v in values if v is not None]
        if not values:
            return "-"
        spread = f" ± {statistics.stdev(values):.3f}" if len(values) > 1 else ""
        return f"{statistics.mean(values):.3f}{spread}"

    groups: dict[str, list] = {}
    for run in expand(spec, name, selected(spec, name) or {}):
        if record := done(name, run):
            label = run["variant"] + "".join(f" {k.split('.')[-1]}={v}" for k, v in run["point"].items())
            groups.setdefault(label, []).append(record)
    lines = [f"## {name}", "", "| Variant | n | min loss | step < 1 | step < 0.1 | train CE | unseen CE |",
             "|---|---|---|---|---|---|---|"]  # fmt: skip
    for label, records in groups.items():
        cells = [cell([r["min_loss"] for r in records])]
        cells += [cell([r["first_step_below"][t] for r in records]) for t in ("1.0", "0.1")]
        cells += [cell([r.get(key) for r in records]) for key in ("ref_ce", "heldout_ce")]
        lines.append(f"| `{label}` | {len(records)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "names", nargs="*", help="experiments of the spec file (default: all, in the order of the file)"
    )
    parser.add_argument("--list", action="store_true", help="list the experiments and their number of runs")
    parser.add_argument("--spec", type=Path, default=SPEC)
    parser.add_argument("--dry-run", action="store_true", help="list the runs left, without training")
    parser.add_argument("--report", action="store_true", help="write the tables, without training")
    args = parser.parse_args()
    spec = load_spec(args.spec)
    loaded: dict = {}  # datasets read once for all runs
    if args.list:
        print("\n".join(f"{n}: {len(expand(spec, n, {}))} runs" for n in spec["experiments"]))
        return
    for name in args.names or spec["experiments"]:
        chosen = selected(spec, name)
        if chosen is None:
            print(f"{name}: waiting for '{spec['experiments'][name]['select']['from']}' to be complete")
            continue
        runs = expand(spec, name, chosen)
        left = [run for run in runs if not done(name, run)]
        print(f"{name}: {len(runs) - len(left)}/{len(runs)} done", flush=True)
        if args.dry_run:
            continue
        for run in [] if args.report else left:
            execute(name, run, spec["experiments"][name].get("engine") == "dataset", loaded)
        (OUT / name).mkdir(parents=True, exist_ok=True)
        (OUT / f"{name}.md").write_text(report(spec, name))


if __name__ == "__main__":
    main()
