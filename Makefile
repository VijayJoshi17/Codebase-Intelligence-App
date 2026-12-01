.PHONY: install models backend frontend mcp test lint build docker eval eval-retrieval

install:          ## Install backend (into .venv) and frontend dependencies
	python3 -m venv .venv
	.venv/bin/pip install -r backend/requirements-dev.txt
	cd frontend && npm install

models:           ## Pull the default local Ollama models
	ollama pull qwen2.5-coder:7b
	ollama pull nomic-embed-text

backend:          ## Run the API on :8000 with auto-reload
	cd backend && ../.venv/bin/uvicorn app.main:app --reload --port 8000

frontend:         ## Run the React dev server on :5173 (proxies /api to :8000)
	cd frontend && npm run dev

mcp:              ## Run the MCP server over stdio (normally your MCP client starts it; see README)
	.venv/bin/python backend/run_mcp.py

test:             ## Run all tests
	cd backend && ../.venv/bin/pytest -q
	cd frontend && npm test

lint:             ## Lint and type-check
	cd backend && ../.venv/bin/ruff check . && ../.venv/bin/ruff format --check .
	cd frontend && npm run typecheck

build:            ## Build the frontend so the API serves it at :8000
	cd frontend && npm run build

eval:             ## Benchmark retrieval and answers with the configured models (see backend/evaluation)
	cd backend && ../.venv/bin/python -m evaluation

eval-retrieval:   ## Benchmark retrieval only, with a local embedding model (no Ollama or API key)
	cd backend && ../.venv/bin/python -m evaluation --retrieval-only --embedder minilm

docker:           ## Build and run the all-in-one container
	docker build -t codebase-intelligence .
	docker run --rm -p 8000:8000 --env-file backend/.env -v codeintel-data:/data codebase-intelligence
