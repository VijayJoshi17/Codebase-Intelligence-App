# Codebase Intelligence

Ask natural-language questions about any GitHub repository. The app clones the repo, splits it into functions, classes and sections, embeds them, builds a file dependency graph, and answers questions with a streamed reply that cites the files and line ranges it used.

![stack](https://img.shields.io/badge/backend-FastAPI-009688) ![stack](https://img.shields.io/badge/frontend-React%20%2B%20Vite-646CFF) ![stack](https://img.shields.io/badge/LLM-Gemini-4285F4)

## Features

- **Chat** with streaming answers, conversation memory, stop/clear, and sources linked to the exact lines on GitHub.
- **Hybrid retrieval**: vector search (cosine) and BM25 keyword search tuned for identifiers like `get_user_by_id`, merged with reciprocal-rank fusion and expanded with related files from the import graph.
- **Dependency graph**: an interactive map of which files import which. Imports are resolved per language: Python (absolute, relative, `src/` layout), JS/TS (relative paths, `index` files, `@/` aliases), Go, Java/Kotlin, C/C++ and Rust.
- **Chunk explorer**: browse every indexed file and see exactly how it was chunked.
- **Multiple repos**: every indexed repo is listed and kept, with live indexing progress. Re-index or delete with one click.
- **Robust indexing**: shallow clones in temp dirs that are always cleaned up, retries with backoff on rate limits, and a repo only counts as `ready` once fully embedded. Lock files, minified, vendored, binary and huge files are skipped.
- **Safe input**: only `https://github.com/<owner>/<repo>` URLs are accepted, so `file://`, `ssh://` and local paths can't reach `git clone`.

## Architecture

```
┌──────────────────────┐   /api (JSON + NDJSON stream)   ┌───────────────────────────────┐
│ React + TypeScript   │ ──────────────────────────────▶ │ FastAPI                       │
│ (Vite, frontend/)    │                                 │ (backend/app)                 │
└──────────────────────┘                                 │  clone → scan → chunk → graph │
                                                         │        → embed → ChromaDB     │
                                                         │  retrieve (vector + BM25)     │
                                                         │        → Gemini (streamed)    │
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
      llm.py              Embedder/Generator interfaces + Gemini implementation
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

Requirements: Python 3.11+, Node 20+, git, and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
make install                         # creates .venv and runs npm install
cp backend/.env.example backend/.env # then set GEMINI_API_KEY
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

## Usage

1. Paste a repo URL in the sidebar (e.g. `https://github.com/pallets/flask`) and click **Index repository**.
2. When it shows **Ready**, ask questions such as:
   - *"What does this project do, and how is it structured?"*
   - *"Where is authentication handled?"*
   - *"How does routing work?"*
3. Open **Dependency graph** to see how files connect. Double-click a node to view its chunks.

## Configuration

All settings go in `backend/.env` (see `backend/.env.example`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(required)* | Gemini API key |
| `GITHUB_TOKEN` | — | Clone private repositories |
| `GENERATION_MODEL` | `gemini-2.5-flash` | Answer model |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model |
| `EMBEDDING_DIMENSIONS` | `768` | Embedding size (smaller = less storage) |
| `DATA_DIR` | `data` | Vector store, graphs, repo registry |
| `TOP_K` | `8` | Chunks passed to the model per question |
| `MAX_FILE_BYTES` | `200000` | Skip files larger than this |

Changing the embedding model or dimensions requires re-indexing your repos.

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Server status and whether an API key is configured |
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

The backend tests use fake embedding/LLM providers and a local fixture repo, so they need no network or API key. CI runs both suites on every push.

## License

MIT, see [LICENSE](LICENSE).
