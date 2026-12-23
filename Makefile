# --- Variables ---

ENV_FILE=.env

# `make publish v0.X.X` publishes that tag; without it, the tag exactly on HEAD (never a .dev version)
VERSION_ARG := $(firstword $(filter v%,$(MAKECMDGOALS)))
ifneq ($(VERSION_ARG),)
$(VERSION_ARG): ; @:
endif
TAG := $(or $(VERSION_ARG),$(shell git describe --tags --exact-match 2>/dev/null))

# Loads UV_PUBLISH_TOKEN (PyPI token) from .env if present; never committed
-include $(ENV_FILE)
export

# ROCm (AMD) vs CUDA/CPU: auto-detect at build time.
# Force with: make notebook ROCM=1   (or ROCM=0 for CUDA/CPU machines like Kaggle)
ROCM ?= $(shell (command -v rocm-smi || command -v amd-smi || test -d /opt/rocm) >/dev/null 2>&1 && echo 1 || echo 0)
ifeq ($(ROCM),1)
UV_TORCH_EXTRA := --extra rocm --no-group cuda
else
UV_TORCH_EXTRA :=
endif

# --- Feature ---

coverage: ## prod-level > 95%
	uv run pytest --runslow --cov=kairos --cov-report=term-missing

test: ## Run the test suite
	uv run pytest -q

converge: ## Converge tests (-s for stdout : take print)
	uv run pytest tests/test_pipeline.py -k "converg" --runslow -v -s

test-slow: ## Run only the slow tests (all tests over ~5 s)
	uv run pytest -m slow -v

lint: ## Check code style
	uv run ruff check .

build: ## Build sdist + wheel into dist/
	rm -rf dist/
	uv build

publish: ## Manual PyPI publish: make publish v0.X.X (or on a tagged HEAD); needs UV_PUBLISH_TOKEN (env or .env)
	@test -n "$(UV_PUBLISH_TOKEN)" || { echo "UV_PUBLISH_TOKEN missing: set it in $(ENV_FILE) (see .env.example)"; exit 1; }
	@test -n "$(TAG)" || { echo "Usage: make publish v0.X.X (HEAD is not on a release tag; try git fetch --tags)"; exit 1; }
	@git rev-parse -q --verify "refs/tags/$(TAG)" >/dev/null || { echo "Tag $(TAG) not found: git fetch --tags"; exit 1; }
	git worktree prune
	rm -rf dist/ .publish-src/
	git worktree add --detach .publish-src $(TAG)
	cd .publish-src && SETUPTOOLS_SCM_PRETEND_VERSION=$(TAG:v%=%) uv build --out-dir ../dist
	git worktree remove --force .publish-src
	@! ls dist | grep -q '\.dev' || { echo "dev version found in dist/: aborting"; exit 1; }
	uv run --with twine twine check dist/*
	uv publish

notebook: ## Working test
	uv run $(UV_TORCH_EXTRA) marimo edit notebook/kairos_pretraining.py

pretrain: ## Full pretraining: HF data -> train -> push to HF (NAME=run-name, CONFIG=..., ARGS="--no-push")
	uv run $(UV_TORCH_EXTRA) kairos pretrain $(or $(CONFIG),pretrain) $(if $(NAME),--name $(NAME),) $(ARGS)

jupyter: ## If you want to use Kaggle T4x2
	uv run $(UV_TORCH_EXTRA) marimo check --fix notebook/kairos_pretraining.py
	uv run $(UV_TORCH_EXTRA) marimo export ipynb notebook/kairos_pretraining.py -o notebook/notebook.ipynb

ddp-smoke: ## 2-process DDP smoke test (gloo/CPU); validates the multi-GPU train path
	KAIROS_DDP_SMOKE=1 uv run pytest -q tests/test_ddp_smoke.py
	

mapper: ## Export full project structure to JSON
	uv run python3 mapper.py --to-json

mapper-lean: ## Export project structure to JSON, excluding scripts/tests/docs
	uv run python3 mapper.py --to-json . project_structure.json --exclude scripts tests docs

fetch-datasets: ## Download keep-it-simple and keep-it-simple-multimodal to data/ (needs access to huggingface.co)
	uv run python scripts/data/fetch_datasets.py

train: ## Real multimodal training from the datasets branch, no push (NAME optional, e.g. pilot-mae-transition-diffusion; omitted NAME is derived); see docs/TRAINING.md
	uv run $(UV_TORCH_EXTRA) kairos pretrain configs/pretrain_real.yaml --no-push $(if $(NAME),--name $(NAME)) $(ARGS)

train-gpu: ## One command on Linux or Windows: python train.py (checks the card, measures the batch, resumes). NAME optional
	python train.py $(if $(NAME),--name $(NAME))

train-full: ## One epoch over 100% of both datasets, no push (NAME optional, e.g. full-diffusion); read docs/TRAINING.md "Scope" first
	uv run $(UV_TORCH_EXTRA) kairos pretrain configs/pretrain_full.yaml --no-push $(if $(NAME),--name $(NAME)) $(ARGS)

eval-checkpoint: ## Plain CE per modality of a checkpoint on real rows (CKPT=checkpoints/kairos-multimodal/pilot-mae-transition-diffusion/checkpoints/best.pt)
	uv run $(UV_TORCH_EXTRA) python scripts/experiments/check_pretraining_readiness.py eval --source hf --spec configs/pretrain_real.yaml --config configs/pretrain_real.yaml --checkpoint $(CKPT) --out eval_$(notdir $(CKPT)).json

sample-pretrain: ## Small multimodal sample run on the local datasets (run fetch-datasets first)
	uv run $(UV_TORCH_EXTRA) kairos pretrain configs/pretrain_sample.yaml --no-push --name sample

datasets-branch: ## Create or update a GitHub branch with both Hub datasets (BRANCH=datasets REMOTE=<url, default origin> TEXT_ROWS=<all> MAX_FILE_MB=90)
	uv run python scripts/data/mirror_datasets_to_github.py --out .datasets-branch --push --branch $(or $(BRANCH),datasets) $(if $(REMOTE),--remote $(REMOTE),) $(if $(TEXT_ROWS),--text-rows $(TEXT_ROWS),) $(if $(MAX_FILE_MB),--max-file-mb $(MAX_FILE_MB),)

mirror-datasets: ## Like datasets-branch but only commits locally in OUT (OUT=../kairos-data TEXT_ROWS=20000); see docs/experiments/share_datasets.md
	uv run python scripts/data/mirror_datasets_to_github.py --out $(or $(OUT),../kairos-data) --text-rows $(or $(TEXT_ROWS),20000)

gpu-bench: ## Seconds/step, tokens/s and peak GPU memory per batch size on the real datasets (needs fetch-datasets)
	uv run $(UV_TORCH_EXTRA) python scripts/experiments/check_pretraining_readiness.py bench --source hf --batch-sizes 4,8,16,32 --steps 50 --out gpu_bench.json

heatmaps: ## Heatmap of the one-example grids, full against equal length (docs/paper/fig_overfit_heatmap.pdf)
	uv run python scripts/experiments/make_heatmaps.py

overfit-report: ## Convergence speed of the one-example grids: results/overfit/convergence_*.json and the paper table
	uv run python scripts/experiments/overfit_report.py

paper-figs: ## Render every figure PDF included in the paper as PNG (embedded by kairos_paper_fr.md)
	uv run python scripts/experiments/render_paper_figs.py

overfit: ## Every overfit test: text ablations, one example per modality, per scale factor (PART="multimodal scale")
	uv run $(UV_TORCH_EXTRA) python scripts/experiments/overfit_suite.py $(if $(PART),--part $(PART)) $(ARGS)

explore: ## Staged hyperparameter search (configs/explore.yaml): noise, scale, optim, mixture, capacity; STAGE= for one
	uv run $(UV_TORCH_EXTRA) python scripts/experiments/explore.py run --source hf $(if $(STAGE),--stage $(STAGE)) $(ARGS)

readiness: ## Check that the model trains on synthetic rows with the dataset schema (CPU, about 4 min)
	uv run $(UV_TORCH_EXTRA) python scripts/experiments/check_pretraining_readiness.py train --per-modality 14 --lr 0.008

build-multimodal: ## Build + push the multimodal dataset (uv sync --group scripts first)
	uv run --group scripts python3 scripts/pretrain/build_keep_it_simple_multimodal.py

dev: ## Install dev + scripts dependency groups (these are uv groups, not extras: `uv sync --group dev`, not `--extra dev`)
	uv sync --group dev --group scripts

format:
	uv run ruff format .


##@ Maintenance
clean: ## Remove python caches and temporary files
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache .venv .ruff_cache .mypy_cache
	@# Remove legacy VS Code Snap environment injections that break devpod/devbox sessions
	-sed -i '/snap\/code/d' ~/.profile ~/.bashrc ~/.bash_aliases 2>/dev/null

opencode-migrate: ## Migrate OpenCode data from Codium snap (any revision), patch bwrap wrapper, restart service
	@CODIUM=$$(find $$HOME/snap/codium -maxdepth 1 -type d -name '[0-9]*' 2>/dev/null | sort -n | tail -1); \
	if [ -z "$$CODIUM" ]; then echo "No Codium snap found in $$HOME/snap/codium"; exit 1; fi; \
	echo "Found Codium data: $$CODIUM/.local/share/opencode"; \
	rm -rf $$HOME/opencode-backup; \
	cp -r $$HOME/.local/share/opencode $$HOME/opencode-backup; \
	cp "$$CODIUM/.local/share/opencode/"opencode.db* $$HOME/.local/share/opencode/; \
	grep -q 'export XDG_DATA_HOME=' /usr/local/bin/opencode || \
		sudo sed -i '/^set -euo pipefail$$/a\export XDG_DATA_HOME="$$HOME/.local/share"' /usr/local/bin/opencode; \
	opencode service restart


#  Automatically collect all targets with descriptions for .PHONY
ALL_TARGETS := $(shell grep -E '^[a-zA-Z_-]+:.*?##' $(MAKEFILE_LIST) | cut -d: -f1)

.PHONY: $(ALL_TARGETS)
