"""Does the model memorize the content, or where each byte sits? Train as `tables` does, then move the sentence.

After 600 steps on the repeated sentence, the reference CE is measured on: the training window, the same sentence
started 1, 5 and 17 bytes later, and a window twice as long as in training. Lower CE on a shifted window means the
content is recognised away from its training position.

Usage: python scripts/experiments/run_position_probe.py [--report]
Results in docs/experiments/results/position_probe.{json,md}, per-step losses in curves/.
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics

import yaml
from run_convergence_experiments import OUT, ROOT, SEEDS
from run_grid import expand, load_spec
from torch.utils.data import DataLoader

from kairos.cli import build_pipeline

SHIFTS = (1, 5, 17)
RESULTS = OUT / "position_probe.json"
VIEWS = ["trained", *(f"shift_{k}" for k in SHIFTS), "double_length"]


def load() -> list[dict]:
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else []


def pipeline(arm: str, view: str):
    # the configuration of the `ablation` grid, so that both experiments train the same models
    config = copy.deepcopy(next(r for r in expand(load_spec(), "ablation") if r["variant"] == arm)["config"])
    if view.startswith("shift_"):
        k = int(view.split("_")[1])
        examples = config["data"]["text_examples"]
        config["data"]["text_examples"] = [{**e, "text": e["text"][k:]} for e in examples]
    if view == "double_length":
        config["data"]["max_len"] *= 2
    path = ROOT / ".work" / "position" / f"{arm}_{view}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config))
    return build_pipeline(path, [])


def run_one(arm: str, seed: int, steps: int) -> dict:
    pipe = pipeline(arm, "trained")
    values: dict[str, float] = {}

    def measure(_logs) -> None:
        for view in VIEWS:
            other = pipe if view == "trained" else pipeline(arm, view)
            loader = DataLoader(other.dataset, batch_size=pipe.data_config.batch_size, shuffle=True)
            values[view] = pipe._reference_loss(loader)

    logs = pipe.overfit_test(
        n_examples=16, steps=steps, seed=seed, mask_p_max=pipe.train_config.mask_p_max,
        mask_reweight=pipe.train_config.mask_reweight, lr=pipe.train_config.lr, after_training=measure,
        checkpoint=ROOT / ".work" / "ckpt" / f"position_{arm}_{seed}.pt",
    )  # fmt: skip
    curve = OUT / "curves" / f"position_{arm}_{seed}.json"
    curve.parent.mkdir(parents=True, exist_ok=True)
    curve.write_text(json.dumps([row["loss"] for row in logs]))
    return {"arm": arm, "seed": seed, "steps": steps, **values}


def report() -> str:
    lines = ["| Model | n | " + " | ".join(VIEWS) + " |", "|---" * (len(VIEWS) + 2) + "|"]
    rows = load()
    for arm in load_spec()["_changes"]:
        mine = [r for r in rows if r["arm"] == arm]
        if mine:
            cells = [f"{statistics.mean(r[view] for r in mine):.2f}" for view in VIEWS]
            lines.append(f"| `{arm}` | {len(mine)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="print and save the table, without training")
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()
    done = {(r["arm"], r["seed"]) for r in load()}
    for seed in [] if args.report else SEEDS:
        for arm in load_spec()["_changes"]:
            if (arm, seed) not in done:
                record = run_one(arm, seed, args.steps)
                RESULTS.write_text("[\n" + ",\n".join(json.dumps(r) for r in [*load(), record]) + "\n]\n")
                print(arm, seed, {view: round(record[view], 2) for view in VIEWS}, flush=True)
    (OUT / "position_probe.md").write_text(report() + "\n")
    print(report())


if __name__ == "__main__":
    main()
