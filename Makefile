.PHONY: install dev test lint fmt typecheck run benchmark benchmark-safety benchmark-research benchmark-parallel clean

# ── Setup ─────────────────────────────────────────────────────────────────────
install:
	uv sync --all-extras

dev:
	uv sync --extra dev

# ── Quality ───────────────────────────────────────────────────────────────────
test:
	uv run pytest tests/ -v --tb=short

test-unit:
	uv run pytest tests/unit/ -v

test-integration:
	uv run pytest tests/integration/ -v

lint:
	uv run ruff check src/ tests/ backend/

fmt:
	uv run ruff format src/ tests/ backend/

typecheck:
	uv run mypy src/

# ── Run ───────────────────────────────────────────────────────────────────────
run:
	uv run uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

run-prod:
	uv run uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 1

# ── Benchmarks ────────────────────────────────────────────────────────────────
benchmark:
	python benchmarks/run_all.py --scenario all --output benchmarks/results/

benchmark-safety:
	python benchmarks/run_all.py --scenario 3 --no-llm --output benchmarks/results/

benchmark-research:
	python benchmarks/run_all.py --scenario 1 --output benchmarks/results/

benchmark-parallel:
	python benchmarks/run_all.py --scenario 2 --output benchmarks/results/

# ── Utilities ─────────────────────────────────────────────────────────────────
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	find . -type f -name "*.pyc" -delete 2>/dev/null; true
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	rm -rf data/db/ data/vector/ data/cold/

# Show project structure
tree:
	find . -not -path '*/\.*' -not -path '*/node_modules/*' \
	       -not -path '*/__pycache__/*' -not -path '*/\*.egg-info/*' \
	       -not -path '*/data/*' | sort | sed 's|[^/]*/|  |g'
