.PHONY: help build up down generate train evaluate test lint clean logs shell env

# ─── Default ───
help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}'

# ─── Docker ───
build: ## Build all Docker images
	docker compose build

up: ## Start services (trainer by default)
	docker compose --profile train up -d

down: ## Stop all services
	docker compose --profile train --profile generate --profile evaluate --profile ollama down

# ─── Workflows ───
generate: ## Generate training datasets
	docker compose --profile generate up dataset-generator

train: ## Run full training pipeline
	docker compose --profile train up trainer

evaluate: ## Evaluate trained models
	docker compose --profile evaluate up evaluator

ollama: ## Start local Ollama server
	docker compose --profile ollama up -d ollama

# ─── Local Development ───
install: ## Install Python dependencies locally
	pip install -r requirements_finetuning.txt

generate-local: ## Generate datasets locally
	python generate_1m_dataset.py --config ech0_finetune_config.yaml

train-local: ## Run training locally
	python ech0_train_orchestrator.py

eval-local: ## Run evaluation locally
	python ech0_evaluation_framework.py

# ─── Quality ───
test: ## Run tests
	python -m pytest tests/ -v --tb=short

lint: ## Run linters (black + flake8)
	black --check *.py tests/
	flake8 *.py tests/ --max-line-length=120 --ignore=E501,W503

format: ## Auto-format code
	black *.py tests/

typecheck: ## Run mypy type checks
	mypy *.py --ignore-missing-imports

# ─── Utilities ───
logs: ## Tail training logs
	@if [ -f ech0_training.log ]; then tail -f ech0_training.log; \
	else docker compose --profile train logs -f trainer 2>/dev/null || echo "No logs found"; fi

shell: ## Open shell in trainer container
	docker compose --profile train run --rm trainer /bin/bash

clean: ## Remove generated artifacts and caches
	rm -rf __pycache__ .pytest_cache .mypy_cache
	rm -rf ech0_training_data/ ech0_checkpoints/ ech0_cache/
	rm -rf ech0_training_logs/ ech0_finetuned_models/
	rm -f ech0_training.log
	rm -f ech0_blog_posts.json ech0_creative_works.json
	rm -f ech0_journal_entries.json ech0_identity_profile.json ech0_memory_palace.json
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

env: ## Create .env from example
	@if [ ! -f .env ]; then cp .env.example .env && echo "Created .env — edit it with your values"; \
	else echo ".env already exists"; fi
