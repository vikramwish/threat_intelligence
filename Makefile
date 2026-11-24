.PHONY: help install data readiness lint format test privacy-guard secret-scan check clean

help: ## Show available workspace commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install: ## Sync Python 3.13 environment and lockfile via uv
	uv sync

data: ## Archive public datasets (SL5, RAND, CISA HTMLs) into data/raw/
	uv run python scripts/prepare_public_data.py

readiness: ## Run full pre-sprint Launch Readiness Dashboard (env, data, live API quotas)
	uv run python scripts/check_readiness.py --ping-apis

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
		git grep -n -I -E '(sk-or-v1-[A-Za-z0-9]{16,}|pt_live_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{35}|AKIA[0-9A-Z]{16})' -- . ':!.env.example' \
			&& (echo "ERROR: Potential secret detected!" && exit 1) || true; \
	fi
	@echo "Secret scan clean."

check: lint test privacy-guard secret-scan ## Run all quality, privacy, and secret checks

clean: ## Remove local build/test caches (preserves data/ and research/)
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage coverage.xml
