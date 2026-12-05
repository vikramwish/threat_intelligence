.PHONY: help install data readiness smoke calib-e2e run-now ws3 ws3-p0 ws3-p1 recover-e3 score-ws3 gate0-freeze verify-paper exp-zerocall m3-status audit-human audit-build-v2 audit-h1 audit-h2 audit-h3 audit-h4 audit-score fonts paper lint format test privacy-guard secret-scan check clean

help: ## Show available workspace commands
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install: ## Sync Python 3.13 environment and lockfile via uv
	uv sync

data: ## Archive public datasets (SL5, RAND, CISA HTMLs) into data/raw/
	uv run python scripts/prepare_public_data.py

readiness: ## Run full pre-sprint Launch Readiness Dashboard (env, data, live API quotas)
	uv run python scripts/check_readiness.py --ping-apis

smoke: ## Run live pre-sprint calibration dry-run + endpoint probe (0 held-out evals touched)
	uv run python -m sl5_ec_falsify calibrate-smoke --probe-models

calib-e2e: ## Map, analyze, and render calibration smoke tables + figures (0 held-out evals touched)
	uv run python -m sl5_ec_falsify map --run-dir results/calibration_smoke
	uv run python -m sl5_ec_falsify analyze --run-dir results/calibration_smoke --out results/calibration_smoke/metrics.json
	uv run python -m sl5_ec_falsify render-outputs --metrics results/calibration_smoke/metrics.json --out-dir results/calibration_smoke/paper

run-now: ## Execute full unattended sprint pipeline (supports JUDGE_BACKEND=auto|perplexity|adaption)
	uv run python scripts/run_full_sprint.py --run-id $(or $(RUN_ID),sprint_main) $(if $(M3_MODEL),--m3-model $(M3_MODEL),) $(if $(JUDGE_BACKEND),--judge-backend $(JUDGE_BACKEND),)

ws3: ## Run WS3 model-call experiments (e.g. `make ws3 EXP=E9` or `EXP=E1,E2 MODELS=M1_frontier,M2_open_base`)
	uv run python scripts/run_ws3_experiments.py --exp $(or $(EXP),E9) $(if $(MODELS),--models $(MODELS),) $(if $(JUDGE_BACKEND),--judge-backend $(JUDGE_BACKEND),) $(if $(DRY_RUN),--dry-run,) $(if $(SKIP_MAP),--skip-map,) $(if $(CALLS),--calls $(CALLS),) $(if $(WORKERS),--workers $(WORKERS),)

ws3-p0: ## Gate 1 P0 live experiments (E4 -> E2 -> E1 -> E3 via Perplexity/Adaption router) + refresh registry
	uv run --no-sync python scripts/run_ws3_experiments.py --exp E4,E2,E1,E3 $(if $(JUDGE_BACKEND),--judge-backend $(JUDGE_BACKEND),) $(if $(WORKERS),--workers $(WORKERS),)
	uv run --no-sync python scripts/build_registry.py

ws3-p1: ## Gate 1 P1 live experiments (E9 -> E5b via Perplexity/Adaption router) + refresh registry
	uv run --no-sync python scripts/run_ws3_experiments.py --exp E9,E5b $(if $(JUDGE_BACKEND),--judge-backend $(JUDGE_BACKEND),) $(if $(WORKERS),--workers $(WORKERS),)
	uv run --no-sync python scripts/build_registry.py

recover-e3: ## Recover disambiguated E3 seed2/seed3 mappings from local disk cache (0 API calls)
	uv run --no-sync python scripts/recover_e3_seeded_mappings.py

score-ws3: ## Score all WS3 experiments (E1-E4, E5b, E9), refresh E5a multi-seed & registry (0 API calls)
	uv run --no-sync python scripts/score_ws3_results.py
	uv run --no-sync python scripts/run_zero_call_analyses.py

gate0-freeze: ## Gate 0: tag sprint-v1-frozen, score GLM-primary metrics, build registry, and audit v1 mismatches
	@if [ -d .git ] && [ -z "$$(git tag -l sprint-v1-frozen)" ]; then git tag sprint-v1-frozen && echo "Tagged sprint-v1-frozen."; else echo "Tag sprint-v1-frozen already present."; fi
	uv run --no-sync python -m sl5_ec_falsify analyze --run-dir results/runs/sprint_main --primary-mapper-slot secondary --out results/summary/metrics_glm.json
	uv run --no-sync python scripts/build_registry.py --metrics results/summary/metrics_glm.json
	uv run --no-sync python scripts/verify_paper.py --audit-only

verify-paper: ## Strict Gate 6/7 check: fail if any paper number or WS1 invariant mismatches registry.json
	uv run --no-sync python scripts/verify_paper.py

exp-zerocall: ## Gate 1 (0 API calls): run WS5, E5a, E6, E7, E8, render figures, and refresh registry.json
	uv run --no-sync python scripts/run_zero_call_analyses.py

m3-status: ## Inspect AutoScientist M3 training completion, win-rate, and live stack IDs
	uv run --no-sync python -m sl5_ec_falsify status-m3 $(if $(DOWNLOAD),--download,)

audit-human: ## Code blinded human audit interactively (supports FAST=1 RESET=1 TARGET_N=50), then refresh metrics & paper
	uv run --no-sync python -m sl5_ec_falsify audit --sheet results/audit/blind_audit_sheet.json $(if $(FAST),--fast,) $(if $(RESET),--reset,) $(if $(TARGET_N),--target-n $(TARGET_N),)
	uv run --no-sync python -m sl5_ec_falsify analyze --run-dir results/runs/$(or $(RUN_ID),sprint_main) --audit-sheet results/audit/blind_audit_sheet.json --unblinding-key results/audit/unblinding_key.json --out results/summary/metrics.json
	uv run --no-sync python -m sl5_ec_falsify render-outputs --metrics results/summary/metrics_glm.json --out-dir results/paper

audit-build-v2: ## WS4: archive tainted v1 audit sheet and generate clean blinded H1/H2/H3 sheets
	uv run --no-sync python scripts/build_human_audit_v2.py --build

audit-h1: ## WS4: interactively code blinded H1 mapper validation (n=80)
	uv run --no-sync python scripts/build_human_audit_v2.py --code h1

audit-h2: ## WS4: interactively code blinded H2 critic precision + NC2 decoys (n=200)
	uv run --no-sync python scripts/build_human_audit_v2.py --code h2

audit-h3: ## WS4: interactively code blinded H3 Theorem 2 valid-and-distinct pools (n=60)
	uv run --no-sync python scripts/build_human_audit_v2.py --code h3

audit-h4: ## WS4: build (if needed) and code 24h intra-rater re-test H4 (n=50)
	@if [ ! -f results/audit/labels_h4.csv ]; then uv run --no-sync python scripts/build_human_audit_v2.py --build-h4; fi
	uv run --no-sync python scripts/build_human_audit_v2.py --code h4

audit-score: ## WS4: score H1-H4 human audits into results/audit/summary_h1_h4.json
	uv run --no-sync python scripts/build_human_audit_v2.py --score

fonts: ## Fetch OFL Old Standard TT + stage TeX Latin Modern Mono fonts for XeLaTeX & figures
	@mkdir -p research/paper_scaffold/fonts
	@for f in OldStandard-Regular.ttf OldStandard-Italic.ttf OldStandard-Bold.ttf; do \
		if [ ! -s "research/paper_scaffold/fonts/$$f" ]; then \
			echo "Fetching $$f (SIL OFL, Google Fonts)..."; \
			curl -fsSL "https://raw.githubusercontent.com/google/fonts/main/ofl/oldstandardtt/$$f" -o "research/paper_scaffold/fonts/$$f"; \
		fi; \
	done
	@for f in lmmono10-regular.otf lmmono10-italic.otf lmmonolt10-bold.otf lmmonolt10-boldoblique.otf; do \
		if [ ! -s "research/paper_scaffold/fonts/$$f" ]; then \
			src=$$(kpsewhich "$$f" 2>/dev/null || true); \
			if [ -n "$$src" ]; then cp "$$src" "research/paper_scaffold/fonts/$$f"; fi; \
		fi; \
	done

paper: fonts ## Render GLM-primary figures/tables, refresh registry, compile XeLaTeX PDF, and verify
	uv run --no-sync python -m sl5_ec_falsify analyze --run-dir results/runs/$(or $(RUN_ID),sprint_main) --primary-mapper-slot secondary --out results/summary/metrics_glm.json
	uv run --no-sync python -m sl5_ec_falsify render-outputs --metrics results/summary/metrics_glm.json --out-dir results/paper
	uv run --no-sync python scripts/build_registry.py --metrics results/summary/metrics_glm.json
	cd research/paper_scaffold && xelatex -interaction=nonstopmode main.tex && bibtex main && xelatex -interaction=nonstopmode main.tex && xelatex -interaction=nonstopmode main.tex
	uv run --no-sync python scripts/verify_paper.py --audit-only
	open research/paper_scaffold/main.pdf

lint: ## Run Ruff lint and formatting checks
	uv run ruff check .
	uv run ruff format --check .

format: ## Auto-format code with Ruff
	uv run ruff format .
	uv run ruff check --fix .

test: ## Run automated pytest suite
	uv run pytest -v

privacy-guard: ## Ensure private research/ and .env are NEVER tracked in git
	@if [ -d .git ]; then \
		tracked=$$(git ls-files .env research/ data/private/); \
		if [ -n "$$tracked" ]; then \
			echo "ERROR: Private files are tracked in git:"; \
			echo "$$tracked"; \
			exit 1; \
		fi; \
	fi
	@echo "Privacy guard clean (research/ and .env untracked)."

secret-scan: ## Scan tracked files for accidentally exposed API tokens
	@if [ -d .git ]; then \
		git grep -n -I -E '(sk-or-v1-[A-Za-z0-9]{16,}|pt_live_[A-Za-z0-9]{16,}|pplx-[A-Za-z0-9]{16,}|sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{35}|AKIA[0-9A-Z]{16})' -- . ':!.env.example' \
			&& (echo "ERROR: Potential secret detected!" && exit 1) || true; \
	fi
	@echo "Secret scan clean."

check: lint test privacy-guard secret-scan ## Run all quality, privacy, and secret checks

clean: ## Remove local build/test caches (preserves data/ and research/)
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage coverage.xml
