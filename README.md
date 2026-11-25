# Codebase Intelligence

Ask natural-language questions about any GitHub repository. The app clones the repo, splits it into functions, classes and sections, embeds them, builds a file dependency graph, and answers questions with a streamed reply that cites the files and line ranges it used.

![stack](https://img.shields.io/badge/backend-FastAPI-009688) ![stack](https://img.shields.io/badge/frontend-React%20%2B%20Vite-646CFF) ![stack](https://img.shields.io/badge/LLM-Ollama%20(local)%20or%20Gemini-4285F4)

## Features

- **Runs fully locally** with [Ollama](https://ollama.com): no API key and no cost, and your code never leaves your machine. Gemini is supported as an optional cloud provider.
- **Chat** with streaming answers, conversation memory, stop/clear, and sources linked to the exact lines on GitHub.
- **Hybrid retrieval**: vector search (cosine) and BM25 keyword search tuned for identifiers like `get_user_by_id`, merged with reciprocal-rank fusion and expanded with related files from the import graph.
- **Dependency graph**: an interactive map of which files import which. Imports are resolved per language: Python (absolute, relative, `src/` layout), JS/TS (relative paths, `index` files, `@/` aliases), Go, Java/Kotlin, C/C++ and Rust.
- **Chunk explorer**: browse every indexed file and see exactly how it was chunked.
- **Multiple repos**: every indexed repo is listed and kept, with live indexing progress. Re-index or delete with one click.
- **Robust indexing**: shallow clones in temp dirs that are always cleaned up, retries with backoff on rate limits, and a repo only counts as `ready` once fully embedded. Lock files, minified, vendored, binary and huge files are skipped.
- **Safe input**: only `https://github.com/<owner>/<repo>` URLs are accepted, so `file://`, `ssh://` and local paths can't reach `git clone`.

## Design

The interface uses graphite neutrals, the Geist and Geist Mono typefaces (bundled, so it works offline) and a single amber accent. Amber marks only the main action, the current selection and cited code, like a highlighter on a printed listing. Citations such as `src/app/main.py:12-40` in an answer are clickable and open the cited lines next to the conversation. The app follows your system's light or dark setting.

The visual pass followed [unslop](https://github.com/heydamir/unslop) by Damir Sokolovsky ([@heydamir](https://x.com/heydamir)), licensed CC BY 4.0. Its spacing, color, type and motion guidelines shaped the tokens in `frontend/src/styles.css`.

## Architecture

```
┌──────────────────────┐   /api (JSON + NDJSON stream)   ┌───────────────────────────────┐
│ React + TypeScript   │ ──────────────────────────────▶ │ FastAPI                       │
│ (Vite, frontend/)    │                                 │ (backend/app)                 │
└──────────────────────┘                                 │  clone → scan → chunk → graph │
                                                         │        → embed → ChromaDB     │
                                                         │  retrieve (vector + BM25)     │
                                                         │   → Ollama / Gemini (stream)  │
                                                         └───────────────────────────────┘
```

```
backend/
  app/
    main.py               FastAPI app factory (also serves frontend/dist in production)
    core/config.py        All settings, read from env / .env
    core/errors.py        Domain errors → HTTP status codes
    api/routes.py         HTTP endpoints
    api/schemas.py        Request/response models
    services/
      repo_url.py         GitHub URL validation + safe repo IDs
      cloning.py          Shallow clone into a self-cleaning temp dir
      scanner.py          Finds indexable files and detects their language
      chunking.py         AST / boundary-aware chunking with line ranges
      graph.py            Import resolution → dependency graph
      llm.py              Embedder/Generator interfaces + Ollama and Gemini providers
      vector_store.py     ChromaDB (cosine) persistence
      keyword_search.py   BM25 for code identifiers
      retrieval.py        Hybrid retrieval + graph expansion
      generation.py       Prompt building + streamed answers
      registry.py         Persistent repo list and indexing status
      indexer.py          Background indexing pipeline
      container.py        Wires the services together
  tests/                  pytest suite (no network or API key needed)
frontend/
  src/
    App.tsx               Layout, routing (#/<repo>/<tab>), banners
    components/           Sidebar, ChatPanel, GraphPanel, ExplorerPanel, ...
    hooks/                useRepos (polling), useChat (streaming)
    lib/                  API client, NDJSON stream parser, types, helpers
```

## Getting started

Requirements: Python 3.11+, Node 20+ and git.

### 1. Install the models (local, free)

Install [Ollama](https://ollama.com/download), start it, and pull a chat model and an embedding model:

```bash
ollama pull qwen2.5-coder:7b     # answers questions (~4.7 GB)
ollama pull nomic-embed-text     # embeddings (~270 MB)
# or simply: make models
```

| Your machine | Chat model to use (`GENERATION_MODEL`) |
| --- | --- |
| 8 GB RAM / no GPU | `qwen2.5-coder:3b` (or `qwen2.5-coder:1.5b`) |
| 16 GB RAM or a GPU with 8 GB+ | `qwen2.5-coder:7b` *(default)* |
| 32 GB+ RAM or a large GPU | `qwen2.5-coder:14b` |

If you pick a different model, pull it and set it in `backend/.env`, e.g. `GENERATION_MODEL=qwen2.5-coder:3b`.

> Prefer the cloud? Set `GEMINI_API_KEY` in `backend/.env` ([get a key](https://aistudio.google.com/apikey)) and the app uses Gemini automatically.

### 2. Install and run the app

```bash
make install                          # creates .venv and runs npm install
cp backend/.env.example backend/.env  # optional: only needed to change defaults
```

Run the API and the UI in two terminals:

```bash
make backend    # http://localhost:8000  (API docs at /docs)
make frontend   # http://localhost:5173
```

Or build the UI once and serve everything from the API:

```bash
make build && make backend   # open http://localhost:8000
```

### Docker

```bash
make docker     # builds the image and serves the app on http://localhost:8000
```

When the app runs in Docker and Ollama runs on your machine, set `OLLAMA_BASE_URL=http://host.docker.internal:11434` in `backend/.env` (on Linux also add `--add-host=host.docker.internal:host-gateway` to `docker run`).

## Usage

1. Type a repository in the sidebar, as `owner/repo` (e.g. `pallets/flask`) or a full GitHub URL, and click **Index**.
2. When it shows **Ready**, ask questions such as:
   - *"What does this project do, and how is it structured?"*
   - *"Where is authentication handled?"*
   - *"How does routing work?"*
3. Click any `file.py:12-40` citation in an answer to see those lines highlighted in the code.
4. Open **Graph** to see how files connect (colored by folder), or **Files** to see how each file was split. Double-click a graph node to open that file.

## Configuration

All settings go in `backend/.env` (see `backend/.env.example`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | `auto` | `ollama`, `gemini`, or `auto` (Gemini if a key is set, else Ollama) |
| `GENERATION_MODEL` | `qwen2.5-coder:7b` / `gemini-2.5-flash` | Answer model |
| `EMBEDDING_MODEL` | `nomic-embed-text` / `gemini-embedding-001` | Embedding model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Where Ollama is running |
| `OLLAMA_NUM_CTX` | `8192` | Context window for answers (lower it if you run out of memory) |
| `OLLAMA_TIMEOUT` | `600` | Seconds to wait for a local answer |
| `GEMINI_API_KEY` | — | Use Gemini instead of local models |
| `EMBEDDING_DIMENSIONS` | `768` | Gemini embedding size |
| `GITHUB_TOKEN` | — | Clone private repositories |
| `DATA_DIR` | `data` | Vector store, graphs, repo registry |
| `TOP_K` | `8` | Chunks passed to the model per question |
| `MAX_FILE_BYTES` | `200000` | Skip files larger than this |

Each repo remembers which embedding model indexed it. If you switch embedding models, the UI asks you to re-index that repo before chatting. Indexing it again does this automatically.

### Troubleshooting

The sidebar footer shows the active provider and model, with a green or red dot. If something is wrong, a banner tells you exactly what, for example:

- *Cannot reach Ollama*: start the Ollama app, or run `ollama serve`.
- *These models are missing. Run: ollama pull …*: run the command shown, then click **Check again**.
- Indexing is slow on CPU: large repos take a while to embed locally. Try a smaller repo first, or use a GPU.

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Active provider and models, and whether they're available (with a fix-it message if not) |
| `GET` | `/api/repos` | List indexed repositories |
| `POST` | `/api/repos` | `{url, force}`: start indexing (returns immediately) |
| `GET` | `/api/repos/{id}` | Status and progress |
| `DELETE` | `/api/repos/{id}` | Delete an index |
| `GET` | `/api/repos/{id}/files` | Indexed files |
| `GET` | `/api/repos/{id}/chunks?path=` | Chunks for one file |
| `GET` | `/api/repos/{id}/graph` | Dependency graph |
| `POST` | `/api/repos/{id}/chat` | `{question, history}`: NDJSON stream of `sources`, `token`, then `done` or `error` events |

## Development

```bash
make test   # pytest + vitest
make lint   # ruff + tsc
```

The backend tests use fake providers (including an in-process fake Ollama server) and a local fixture repo, so they need no network, models or API key. CI runs both suites on every push.

## License

MIT, see [LICENSE](LICENSE).
