# Paper experiments to rerun with the three model fixes

Run every command from the repository root, on a dedicated branch. Evidence for the fixes so far: one image row,
single scale, plus `ablations/baseline.yaml` (4 scales, text, 150 steps, seed 0): loss 1.06 with the fixes, 5.13 without.
Step 1 checks the other modalities at 4 scales.

## One command

`python experiments.py` does everything below except `fig:pilots`, in a copy of the repository, and
resumes where it stopped. The sections below are the same commands one by one.

## 0. Setup (once, ZIP applied)

```bash
git switch -c fixes
pip install -e .          # or `uv sync --group dev --group scripts`
make fetch-datasets       # needs huggingface.co; scripts can also read the GitHub `datasets` branch
sed -i 's/^model:$/model:\n  codec_mixer_residual: true\n  absolute_positions: true\n  tie_word_embeddings: false/' \
  configs/pretrain*.yaml configs/ablations/*.yaml

# scripts skip finished runs: back up, then remove the old results
mkdir -p ../results_before && cp -r docs/experiments/results docs/paper ../results_before/
cd docs/experiments/results
rm -rf overfit explore scale_grid memorization_scaling memorization_isolation lr_seeds learning_curves curves
rm -f tables*.json flow*.json heldout*.json curriculum*.json training_algorithms.jsonl
cd ../../..
# old checkpoints and row caches must not be resumed
for d in ~/.cache/kairos_explore /tmp/{scale_grid,memscale,memiso,learning_curves,curves,lr_seeds,ablations}; do
  [ -e "$d" ] && mv "$d" "$d.before"
done
```

`sed -i` is the GNU form (on macOS: `gsed`).

## 1. Check at 4 scales

```bash
python scripts/experiments/overfit_suite.py --part multimodal
```

Compare with `../results_before/results/overfit/report.md`.

## 2. One block per paper item

Resumable scripts: after an interruption, rerun the same command.

### tab:tokenizer, tab:realtokens (data only, no rerun). tab:configs (recount parameters)

```bash
python scripts/experiments/check_pretraining_readiness.py data --source hf --spec configs/pretrain_real.yaml
```

### tab:seeds and tab:qkv-sharing

```bash
python scripts/experiments/run_convergence_experiments.py tables
python scripts/experiments/run_convergence_experiments.py report
```

### tab:sweeps (no script: this generates the variants)

```bash
python - <<'EOF'
import copy, subprocess, sys, yaml
def run(arm, key=None, value=None, steps=600, layers=None):
    cfg = yaml.safe_load(open(f"configs/ablations/{arm}.yaml"))
    if key:
        section, name = key.split(".")
        cfg[section][name] = value
    if layers:
        cfg["model"]["n_layers"] = layers
    path = f"/tmp/sweep_{arm}_{key}_{value}.yaml"
    yaml.safe_dump(cfg, open(path, "w"))
    print(f"=== {arm} {key}={value}", flush=True)
    subprocess.run([sys.executable, "-m", "kairos.cli", "overfit", path, "--steps", str(steps), "--seed", "0",
                    "--log-every", "0"], check=True)
for n in (1, 2, 4): run("baseline", "model.n_layers", n)
run("baseline", "model.n_layers", 8, steps=300)
run("moe_top1"); run("moe_top2")
for c in (3.0, 30.0): run("codec_conv_cpg8", "train.mask_reweight_clip", c)
for b in (4, 8, 16):
    run("baseline", "model.attnres_block_size", b, layers=4)
for s in (2, 3, 4): run("baseline", "model.num_scales", s)
for l in (64, 128, 256): run("baseline", "data.max_len", l)
for b in (1, 4, 16): run("baseline", "data.batch_size", b)
EOF
```

Check each setting against section 2 to 6 of `ablations_codec_attention.md` before quoting: the original runs were
manual.

### tab:objective

```bash
python scripts/experiments/run_convergence_experiments.py flow
python scripts/experiments/run_convergence_experiments.py heldout
python scripts/experiments/run_convergence_experiments.py curriculum
python scripts/experiments/run_convergence_experiments.py report
```

### tab:optarms

```bash
python scripts/experiments/run_training_algorithms.py sweep
python scripts/experiments/run_training_algorithms.py final
python scripts/experiments/run_training_algorithms.py report
```

### tab:overfitmm, tab:overfitscale (full and cropped), tab:overfitspeed, fig:overfitheat

```bash
python scripts/experiments/overfit_suite.py --part multimodal scale scale_equal text_crop lr_probe
make overfit-report
make heatmaps
```

### fig:memscale, tab:memscale

```bash
python scripts/experiments/memorization_scaling.py
```

### tab:memiso

```bash
python scripts/experiments/memorization_isolation.py run
python scripts/experiments/memorization_isolation.py table
```

### tab:realstart

```bash
bash scripts/experiments/run_lr_seeds.sh
```

### tab:scalegrid

```bash
python scripts/experiments/modality_scale_grid.py run
python scripts/experiments/modality_scale_grid.py table
python scripts/experiments/modality_scale_grid.py plot
```

### tab:curves (figure of the learning curves included)

```bash
until bash scripts/experiments/run_curve_seeds.sh | tee /dev/stderr | grep -q "all seeds done"; do :; done
python -c "
import sys; sys.path.insert(0, 'scripts/experiments')
import learning_curves as lc
d = 'docs/experiments/results/learning_curves'
lc.plot_seeds([f'{d}/learning_curves_real_seed{s}.json' for s in (0, 1, 2)], 'docs/paper/fig_learning_curves.pdf')
"
```

### fig:pilots (curriculum against pure diffusion; GPU advised)

```bash
make train NAME=pilot-mae-transition-diffusion
make train NAME=pilot-diffusion ARGS="--set train.mae_epochs=0 --set train.transition_epochs=0"
make eval-checkpoint CKPT=checkpoints/kairos-multimodal/pilot-mae-transition-diffusion/checkpoints/best.pt
make eval-checkpoint CKPT=checkpoints/kairos-multimodal/pilot-diffusion/checkpoints/best.pt
```

The three `fig_pilot_*.pdf` come from `python scripts/experiments/pilot_curves.py`, which reads the runs from the
`origin/models` weights branch: push the two runs there first (see `docs/TRAINING.md`).

## 3. Patch-size sweep (single scale)

```bash
python scripts/experiments/run_stride_sweep.py --fixes          # 5 modalities, 5 patch sizes, seeds 0 and 1
python scripts/experiments/run_stride_sweep.py --fixes --report
```

## 4. After the runs

```bash
make paper-figs
make test
```

Then update the text and tables. `plot_stride_heatmap.py` does not read `results/stride_sweep/fixed/` yet.
