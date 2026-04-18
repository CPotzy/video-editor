.PHONY: install test serve dev-frontend dev lint format clean cli-test

# ─── Install ─────────────────────────────────────────────────────────────────

install:  ## Install backend (editable) with dev extras
	cd backend && pip install -e ".[dev]"

# ─── Testing ─────────────────────────────────────────────────────────────────

test:  ## Run backend test suite
	cd backend && pytest tests/ -v

# ─── Development Servers ─────────────────────────────────────────────────────

serve:  ## Start FastAPI backend with hot-reload
	cd backend && uvicorn api.app:app --reload --port 8000

dev-frontend:  ## Start Next.js frontend dev server
	cd frontend && npm run dev

dev:  ## Run backend and frontend in parallel
	$(MAKE) serve & $(MAKE) dev-frontend

# ─── Linting & Formatting ───────────────────────────────────────────────────

lint:  ## Lint backend with ruff
	ruff check backend/

format:  ## Auto-format backend with ruff
	ruff format backend/

# ─── Cleanup ─────────────────────────────────────────────────────────────────

clean:  ## Remove build artefacts and caches
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".next" -exec rm -rf {} + 2>/dev/null || true
	rm -rf backend/dist backend/build

# ─── CLI Smoke Test ──────────────────────────────────────────────────────────

cli-test:  ## Run the CLI on a test video
	cd backend && reels-cli process test_video.mp4 --out ./clips/

# ─── Help ────────────────────────────────────────────────────────────────────

help:  ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'
