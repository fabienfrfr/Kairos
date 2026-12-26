"""Write the plans of the section 5.7 runs next to their results, in the format of results/overfit/plans/.

Usage: python scripts/experiments/pilot_plans.py   (the plans are read back by tests/test_pilot_plans.py against the saved runs)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import check_pretraining_readiness as rd
import memorization_isolation as iso
import memorization_scaling as mem

PLANS = ROOT / "docs" / "experiments" / "results" / "pilot_plans"


def plans() -> dict[str, dict]:
    return {
        "lr_seeds": {
            "plan": {"command": "scripts/experiments/run_lr_seeds.sh", "spec": "configs/pretrain_real.yaml", "rows_per_modality": 10,
                     "batch_size": 4, "lrs": [0.001, 0.003, 0.008], "seeds": [0, 1], "scale_factors": rd.REAL_SCALE_FACTORS},
        },
        "learning_curves": {
            "plan": {"command": "scripts/experiments/run_curve_seeds.sh", "spec": "configs/pretrain_real.yaml", "rows": 8, "steps": 400,
                     "batch_size": 4, "lr": 0.008, "eval_every": 25, "seeds": [0, 1, 2],
                     "scale_factors": rd.REAL_SCALE_FACTORS, "reference": "learning_curves/learning_curves_real_audio32.json"},
        },
        "memorization_scaling": {
            "plan": {"command": "scripts/experiments/memorization_scaling.py", "spec": "configs/pretrain_real.yaml", "sizes": list(mem.SIZES),
                     "crop_tokens": mem.TARGET, "passes": mem.PASSES, "batch_size": 1, "lr": 0.008, "seed": mem.SEED,
                     "steps": "passes x windows", "eval_batches": {"1": 16, "2": 16, "4": 32, "8": 64},
                     "eval_batches_note": "raised until the evaluation covers every unseen window; it does not change the value", "scale_factors": rd.REAL_SCALE_FACTORS},
        },
        "memorization_isolation": {
            "plan": {"command": "scripts/experiments/memorization_isolation.py", "spec": "configs/pretrain_real.yaml", "crop_tokens": mem.TARGET,
                     "arms": {k: [list(m) for m in v] for k, v in iso.ARMS.items()}, "passes": mem.PASSES, "batch_size": 1, "lr": 0.008,
                     "seed": mem.SEED, "seeds": list(iso.SEEDS), "long_arms": iso.LONG,
                     "scale_factors": rd.REAL_SCALE_FACTORS},
        },
    }  # fmt: skip


def main() -> None:
    PLANS.mkdir(parents=True, exist_ok=True)
    for name, plan in plans().items():
        (PLANS / f"{name}.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
