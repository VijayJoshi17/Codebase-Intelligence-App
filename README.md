# Codebase Intelligence

Ask natural-language questions about any GitHub repository. The app clones the repo, splits it into functions, classes and sections, embeds them, builds a file dependency graph, and answers questions with a streamed reply that cites the files and line ranges it used.

![stack](https://img.shields.io/badge/backend-FastAPI-009688) ![stack](https://img.shields.io/badge/frontend-React%20%2B%20Vite-646CFF) ![stack](https://img.shields.io/badge/LLM-Ollama%20(local)%20or%20Gemini-4285F4)

## Features

- **Runs fully locally** with [Ollama](https://ollama.com): no API key and no cost, and your code never leaves your machine. Gemini is supported as an optional cloud provider.
- **Chat** with streaming answers, conversation memory, stop/clear, and sources linked to the exact lines on GitHub.
- **Follow-up questions understand the conversation**: "how is error handling done in *that*?" is rewritten into a standalone question before the code is searched, and the answer shows how it was understood. See [Conversations](#conversations).
- **Syntax-aware chunking for 300+ languages**: code is split into functions, classes and methods with [tree-sitter](https://tree-sitter.github.io/) (Python uses its own `ast`), and each chunk is embedded with its enclosing class and signature. See [How code is chunked](#how-code-is-chunked).
- **Agentic RAG (Deep mode)**: an agent researches before answering. It searches the code, looks up symbols, reads line ranges, follows callers and callees, and lists modules, deciding each next step from what it found. Every step streams into the answer as a clickable trace. Fast mode (one GraphRAG pass) stays the default.
- **GraphRAG**: a knowledge graph of the code's functions, classes and methods, connected by *calls*, *contains* and *imports*. It's split into modules (communities) with Louvain clustering, and each module gets an LLM-written summary. Specific questions walk the call graph around the symbols involved (local search). Broad questions use the module summaries (global search) and the repo map.
- **Repo map**: the most central files and their key classes and functions, ranked with PageRank over imports and calls (as in [aider](https://aider.chat/docs/repomap.html)). Broad questions like "how is this organised?" get the central files' code and the map. See [Repo map](#repo-map).
- **Query expansion**: before searching, the model guesses the identifiers the answering code likely contains ("default retry settings" → `defaultRetryOptions`), which are searched with the question. See [Query expansion](#query-expansion).
- **Hybrid retrieval**: vector search (cosine) and BM25 keyword search tuned for identifiers like `get_user_by_id`, merged with reciprocal-rank fusion and expanded with related files from the import graph.
- **Guided tour for onboarding**: one page that shows where to start in a repository: the files to read first (entry points, then the most central files) with their key classes and functions, a map of the modules and which ones build on which, and an optional guide written by the model and saved per commit. See [Guided tour](#guided-tour).
- **Git history: why the code is the way it is**: indexing keeps the last 300 commits' messages and who last changed each line, so answers to *why*, *when* and *who* questions quote the commits that wrote the code, Deep mode and the MCP server get a `get_history` tool, and the code panel lists the commits behind the lines you're reading. See [Git history](#git-history).
- **Change impact analysis**: paste a diff or a GitHub pull request and see what it affects: the functions it changes, the code that calls them (callers of callers, up to six levels), the files that import a changed file, the tests that exercise it and the modules it reaches, with a risk grade and an optional review from the model. See [Change impact analysis](#change-impact-analysis).
- **MCP server for coding agents**: Claude Code, Cursor and other MCP clients can search your indexed repositories, follow the call graph and run impact analysis through the same tools Deep mode uses. See [MCP server](#mcp-server).
- **Dependency graph**: an interactive map of which files import which. Imports are resolved per language: Python (absolute, relative, `src/` layout), JS/TS (relative paths, `index` files, `@/` aliases), Go, Java/Kotlin, C/C++ and Rust.
- **Chunk explorer**: browse every indexed file and see exactly how it was chunked.
- **Multiple repos**: every indexed repo is listed and kept, with live indexing progress. Re-index or delete with one click.
- **Indexes stay fresh by themselves**: every 30 minutes each indexed branch is checked for new commits (one `git ls-remote`, no clone) and re-indexed if it moved, or straight away from a GitHub push webhook. A repository keeps answering from its current index while the new one is built. See [Keeping indexes fresh](#keeping-indexes-fresh).
- **Fast re-indexing**: re-indexing only embeds code that changed and only re-summarises modules whose files changed, so pulling in a new commit takes seconds instead of minutes. See [Re-indexing](#re-indexing).
- **Robust indexing**: shallow clones in temp dirs that are always cleaned up, retries with backoff on rate limits, and a repo only counts as `ready` once fully embedded. If indexing fails part-way, the previous index keeps working. Lock files, minified, vendored, binary and huge files are skipped.
- **Safe input**: only `https://github.com/<owner>/<repo>` URLs are accepted, so `file://`, `ssh://` and local paths can't reach `git clone`.

## Design

The interface uses graphite neutrals, the Geist and Geist Mono typefaces (bundled, so it works offline) and a single amber accent. Amber marks only the main action, the current selection and cited code, like a highlighter on a printed listing. Citations such as `src/app/main.py:12-40` in an answer are clickable and open the cited lines next to the conversation. Each question stays pinned above its answer while you scroll. A switch in the sidebar picks System, Light or Dark, and the sidebar can be resized by dragging its edge (double-click to reset); both are remembered per browser.

The visual pass followed [unslop](https://github.com/heydamir/unslop) by Damir Sokolovsky ([@heydamir](https://x.com/heydamir)), licensed CC BY 4.0. Its spacing, color, type and motion guidelines shaped the tokens in `frontend/src/styles.css`.

## How GraphRAG works here

GraphRAG ([Edge et al., 2024](https://arxiv.org/abs/2404.16130)) builds a knowledge graph from the source material, groups it into communities and summarises each one, then answers from both the graph and the summaries. This app adapts it for code:

| Step | What happens | Where |
| --- | --- | --- |
| Entities | Functions, classes and methods with their real line spans, from each file's syntax outline (Python `ast`, tree-sitter for other languages) | `services/syntax.py`, `services/knowledge_graph.py` |
| Relationships | `calls` taken from the call sites in the syntax tree (resolved within the class, the file, then imported files; ambiguous names are skipped), `contains`, and file `imports` | `services/knowledge_graph.py`, `services/graph.py` |
| Communities | Louvain clustering over files, weighted by imports and cross-file calls; files with no links are grouped by folder | `services/knowledge_graph.py` |
| Summaries | The LLM writes a title and summary per community while indexing; summaries are embedded | `services/community_summaries.py` |
| Local search | Symbols named in the question and in the top hits, plus their callers and callees | `services/retrieval.py` |
| Global search | The module summaries closest to the question, more of them for broad questions | `services/retrieval.py` |
| Repo map | For broad questions, the most central files' code and a ranked outline of the repository (see [Repo map](#repo-map)) | `services/repo_map.py` |

Extracting the graph needs no LLM calls, so it's fast even for large repos. Because it comes from the syntax tree, Go receivers (`func (s *Server) Run()` → `Server.Run`), C++ out-of-line methods (`int Svc::helper()` → `Svc.helper`), Rust `impl` blocks and Kotlin, Swift, C# and Ruby classes all produce the same class → method structure as Python. Only the module summaries use the model, and `GRAPH_SUMMARY_LIMIT` caps how many are written (the rest keep a summary built from their files and symbols). With local models this stage adds roughly 5 to 15 seconds per module.

## How code is chunked

Retrieval can only return what chunking produced, so chunks follow the code's structure instead of fixed-size windows. Every file gets a language-independent *outline* (`services/syntax.py`): its functions, classes and methods with exact line spans, signatures and the calls inside them. Python uses the standard `ast` module. Other languages use [tree-sitter](https://tree-sitter.github.io/) grammars from [`tree-sitter-language-pack`](https://pypi.org/project/tree-sitter-language-pack/), so JavaScript, TypeScript, Go, Rust, Java, Kotlin, C, C++, C#, Ruby, PHP, Swift, Scala, Dart, Lua, Elixir, Haskell, Zig, Solidity and many more are all parsed properly.

From the outline (following the split-then-merge idea of [cAST, Zhang et al., 2025](https://arxiv.org/abs/2506.15655)):

- each function or class becomes one chunk, including its doc comment, decorators and annotations;
- a class too big for one chunk becomes a header chunk (signature, docstring, fields) plus one chunk per method;
- a function too big for one chunk is split into windows that break on blank lines;
- top-level constants (`const defaultRetryOptions = {...}`, `DEFAULTS = {...}`, Rust `const`/`static`, Go `const`/`var`) are definitions too, kept whole, and linked to the code that uses them ("uses" edges in the graph); in tests, docs and examples they stay part of the surrounding code;
- other module-level code between definitions (imports) is grouped;
- tiny neighbouring definitions of the same kind (one-line getters) share a chunk, so search doesn't see hundreds of two-line pieces.

Each code chunk also carries a **context line**, its enclosing class and signature, for example `class Signer(SigningAlgorithm) › def sign(self, value)`. It is embedded and keyword-indexed with the chunk, so a piece of a long method still says what it belongs to. This is a cheap, LLM-free form of Anthropic's [contextual retrieval](https://www.anthropic.com/news/contextual-retrieval).

The same outline builds the knowledge graph, so symbols, methods and call edges work in every parsed language. Markdown is split on headings, and config and data files use line windows. If a grammar can't be loaded (for example offline on first use), that file falls back to the previous declaration-keyword heuristics, so indexing never fails because of a parser.

Grammars are downloaded once on first use (about 1 MB each) and cached. To fetch the common ones ahead of time, for example before going offline, run `python -m app.services.syntax --prefetch` from `backend/`. The Docker image does this at build time.

## Re-indexing

Click **Re-index** (or index the same URL again) to pull the latest commit. Most of a repository doesn't change between commits, so re-indexing re-uses what it can:

- **Embeddings** are keyed by each chunk's content (path, kind, symbol, context and text, but not line numbers). A chunk that is unchanged, or only moved because lines were added above it, keeps its embedding. Only new or edited code is embedded.
- **Module summaries** are keyed by the files in the module and their contents. A module whose files didn't change keeps its LLM-written summary, so re-indexing makes no LLM calls for it.
- **The new index is built before the old one is replaced.** New embeddings are computed while the previous index is still searchable, then swapped in at once. If embedding fails part-way (Ollama stopped, a rate limit), the repo shows the error and the previous index keeps working.

Embeddings are only re-used when the repo was indexed with the same embedding model. After switching models everything is embedded again, but module summaries are still re-used because their text doesn't depend on the embedding model. The indexing screen shows how much was re-used ("12 of 12 new · 1,103 unchanged").

Measured with `nomic-embed-text` on CPU on `pallets/itsdangerous` (179 chunks): a full index took 58 s, re-indexing with no changes 2.9 s, and re-indexing after editing one function 3.4 s, most of which is the `git clone`.

## Keeping indexes fresh

Indexed repositories follow their branch without anyone clicking **Re-index**:

- **Polling**: every `AUTO_UPDATE_MINUTES` (30) a background thread asks GitHub for the head commit of each indexed branch with `git ls-remote`, which is one small request and no clone, and re-indexes the ones that moved. Because [re-indexing](#re-indexing) only embeds changed code, a typical push takes seconds. The first check waits one interval, so starting the server doesn't hit GitHub straight away.
- **Webhook**: for updates within seconds of a push, add a webhook to the repository on GitHub (**Settings → Webhooks**): payload URL `https://<your server>/api/webhooks/github`, content type `application/json`, *Just the push event*, and a secret, which you also set as `GITHUB_WEBHOOK_SECRET`. Deliveries are checked against the `X-Hub-Signature-256` signature; pushes to other branches, unindexed repositories and commits already indexed are ignored. The endpoint is off when no secret is set.
- **Per repository**: the **auto-update** switch under the repository name turns both off for that repository, and the refresh button next to it checks for new commits right away (even when auto-update is off). The header shows when it was last checked.

While a repository is being re-indexed, its current index keeps answering: chat, the tour, impact analysis and the MCP server all use it until the new index is swapped in, and a notice shows the progress. The repository's commit only changes once the new index is ready. If an update fails, the previous index stays in use and a warning offers to try again. Only the very first index of a repository has to finish before it can be used.

## Conversations

The model sees the last few messages (`HISTORY_TURNS`), but code search only sees the text it's given. A follow-up like "how is error handling done in *that*?" would search for error handling in general. So before searching, the model rewrites a follow-up into a standalone question using the conversation, for example "How is error handling done in the `WebSearchAgent` class in `app/agents/web_search.py`?". The rewrite and the user's own wording are searched together, which retrieves better than either alone, and the answer still responds to what was actually asked. The question card shows "Understood as …" whenever a question was rewritten.

First questions are never rewritten. If the rewrite fails or looks wrong, the original question is used. The rewrite costs one short model call per follow-up; when query expansion is on as well, the same call also writes the search terms, so a follow-up costs one extra call, not two. `REWRITE_FOLLOWUPS=false` turns it off.

## Query expansion

Questions and code often use different words: "where are the default retry settings defined?" is answered by `const defaultRetryOptions = {...}`. Keyword search only matches words that appear in the code, and the embedding model only partly bridges the gap. So before searching, the model lists identifiers and terms the answering code is likely to contain (it doesn't answer the question), and those are searched together with the question (`services/query_expansion.py`). This is the code-search form of query expansion / [HyDE](https://arxiv.org/abs/2212.10496). The question card shows the terms under "Also searched".

It costs one short model call per question (about 1 to 2 seconds on OpenRouter, several seconds with a small local model on CPU), and on OpenRouter's free tier it uses part of the daily request limit. For follow-ups it shares one call with the rewrite (see [Conversations](#conversations)). Results are cached per question, and if the call fails the question is searched as asked. `EXPAND_QUERIES=false` turns it off.

In the benchmark, with the small local `llama3.2:3b` writing the terms, it raised file recall from 88% to 95%, Hit@5 from 90% to 97% and MRR from 0.76 to 0.84; locate questions went from 71% to 86%. Keyword search also counts a definition's name more than its body (`defaultRetryOptions` matching "default retry" is stronger evidence than a doc comment mentioning "default").

## Repo map

Similarity search answers specific questions well but broad ones badly: no code looks like "how is this project organised?". So every index also ranks the repository's files and symbols, an idea from [aider's repo map](https://aider.chat/docs/repomap.html), using the graphs the index already has (`services/repo_map.py`):

- **Files** are ranked by how much the rest of the code depends on them (PageRank over imports and cross-file calls) combined with how many other parts they use. Core files do both. The combination is a geometric mean, so a small module that everything imports but that uses nothing (exceptions, type guards) doesn't top the list. Conventional entry points (`index.ts`, `main.go`, `__init__.py`, `lib.rs`...) get a boost, larger files count a little more, and tests, docs, examples and type files are down-weighted.
- **Symbols** are ranked by PageRank over the call graph (being called by important code makes a function important), scaled by their file's rank.

The result is a compact outline, most important first. The start of the map for [ky](https://github.com/sindresorhus/ky):

```
source/core/Ky.ts
  getCurrentTime = (): number =>
  raceWithTimeout = <T>(promise: Promise<T>, milliseconds: number): Promise<T | typeof timedOut> =>
  ...
  class Ky
    #getRemainingTotalTimeout(): number
    #getNormalizedOptions(): NormalizedOptions
    ...
source/utils/merge.ts
  deepMergeInternal = <T>(isRoot: boolean, ...sources: Array<Partial<T> | undefined>): T =>
  ...
source/index.ts
  createRequest = (input: Input, getOptions: () => Options): ResponsePromise =>
  createInstance = (defaults?: Partial<Options>): KyInstance =>
```

Within a file, symbols are ranked by how much other code calls them, so a heavily used private helper can outrank a public method that is called from outside the repository (here `Ky.create`).

For broad questions, the code of the most central files is added right after the best search hits (`REPO_MAP_CHUNKS`) and the outline goes into the prompt (`REPO_MAP_FILES`). Deep mode has a `repo_map` tool. Ranking needs no LLM calls and takes well under a second. Repos indexed before the repo map get ranked on first use; re-indexing stores the ranks.

In the benchmark this raised file recall on architecture questions from 54% to 100% and overall recall from 85% to 88%, with the other question types unchanged. There are only two architecture questions so far and the ranking was tuned while looking at those repositories, so treat the 100% as optimistic.

## Deep mode (Agentic RAG)

Switch **Fast / Deep** under the question box. Deep mode runs a short research loop instead of a single retrieval pass:

1. The model gets ten tools: `search_code`, `find_symbol`, `read_symbol`, `read_code`, `get_callees`, `get_callers`, `get_history`, `repo_map`, `list_modules`, `list_files`. They're thin wrappers around the hybrid search, the knowledge graph and the indexed chunks.
2. It calls tools, reads the results and decides what to look at next, up to `AGENT_MAX_STEPS` (6) calls.
3. It answers from what it read, and everything it read becomes the answer's sources. If it runs out of steps, the answer is written from the gathered evidence. If it tries to answer without looking anything up, a search runs first so the answer is grounded.

Gemini and Ollama models with tool support (such as `qwen2.5-coder` and `llama3.1`) use native tool calling. Models without it fall back automatically to a plain-text JSON protocol. Deep answers take several model calls, so expect them to be a few times slower than Fast, especially with local models. Use Deep for multi-step questions like "how does a request get from the route to the database?".

## Guided tour

Open **Tour** for an onboarding view of the repository, built from the index without a model:

- **Read these first**: the most central source files from the [repo map](#repo-map), with up to two entry points (`main`, `cli`, `app`, `server`... files that use other files) leading. Each file says why it matters (how many files import it, how many it uses, which module it anchors) and lists its key public classes, functions and constants. Click a symbol to see its code, or a file to open it in **Files**.
- **How it fits together**: the modules GraphRAG found, connected where one module's files import or call another's. Module graphs are full of cycles, so they're laid out like the first steps of a Sugiyama layout: a greedy ordering (Eades, Lin and Smyth) keeps the heaviest dependencies pointing one way, and each module sits above the modules it uses, with the foundations at the bottom. Tests, docs, examples and config-only modules are listed but kept out of the map.
- **Modules**: each module's summary, the modules it uses and is used by, its key symbols and its files.

**Write the guide** has the model read the README, the central files and the modules, and write a short onboarding guide: what the project is, how the code is organised, how the main path through it works, what to read in which order, and where to make common changes, with clickable citations. It's saved for the indexed commit, so it's written once and opens instantly afterwards; **Rewrite** makes a new one, and re-indexing a new commit starts fresh.

## Git history

Code shows *what* happens; commit messages often say *why*. While a repository is indexed, the last `GIT_HISTORY_COMMITS` (300) commits are fetched and two things are kept before the clone is deleted:

- **The log**: each commit's message, author, date and the files it touched (`git log --name-only`).
- **Blame**: for every source file those commits touched, which commit last changed each line (`git blame -w`), stored as runs of lines. Lines older than the window count as "older"; in a repository with fewer commits than the window, the first commit is credited with what it wrote.

Any line range, such as a function or a citation, then maps to the commits that wrote its current lines and how many lines each wrote. That's used in three places:

- **Answers**: in Fast mode, a question about *why*, *when*, *who* or *what changed* adds the history of the retrieved code (commit subjects and messages) to the prompt, and the model cites commits by their short hash. Deep mode and the MCP server get a `get_history` (`code_history` in MCP) tool for a function, class, method or line range.
- **The code panel**: under any cited or opened code, **Who wrote these lines** lists the commits behind them, with their messages and links to GitHub.
- **The API**: `GET /api/repos/{id}/history`.

Collecting history takes about a second for a repository like Flask (300 commits, 23 files blamed) and is capped at 90 seconds; if it fails, indexing carries on without it. Set `GIT_HISTORY_COMMITS=0` to clone only the latest commit, as before.

## Change impact analysis

Open **Impact**, paste a pull request URL or the output of `git diff`, and click **Analyse**.

1. The diff is parsed keeping the line numbers of the *old* side, because the index describes the code before the change.
2. Each changed line is matched to the innermost function, method or class that contains it. An added line belongs to the symbol it was inserted into (an indented line added after a function's last statement counts as part of that function).
3. The call graph is walked upwards breadth-first: code that calls a changed symbol (depth 1), code that calls *that* (depth 2), and so on, up to the depth you pick (3 by default, at most 6). Each affected symbol shows which call leads back to the change.
4. Files that import a changed file are listed even where no call was resolved, and test files are picked out from both lists.
5. A risk grade (low, medium or high) is worked out from how far the change reaches, how many modules it touches, whether deleted code is still called, and whether any tests cover it. The reasons are shown, so the grade can be checked rather than trusted.

All of this is graph work on the existing index and takes milliseconds without a model. With **Write a review with the model** checked, the model also gets the diff, the code of the changed functions and of their direct callers, and writes a short review (what changed, what it affects, what could break, what to test) with citations you can click.

Pull requests are fetched from the GitHub API (set `GITHUB_TOKEN` for private repositories or to avoid rate limits). Line numbers refer to the indexed commit, so for exact results index the branch the pull request is based on; a notice says when they differ.

## MCP server

`app/mcp_server.py` is a [Model Context Protocol](https://modelcontextprotocol.io) server that gives coding agents the same tools Deep mode uses, for every repository indexed in the app:

| Tool | What it does |
| --- | --- |
| `list_repos` | The indexed repositories, with commit, size and languages |
| `search_code` | Hybrid (vector + keyword) search over code and docs |
| `find_symbol`, `read_symbol` | Look up and read functions, classes and methods by name |
| `read_code` | Read a line range of a file |
| `get_callers`, `get_callees` | Follow the call graph |
| `repo_map`, `list_modules`, `list_files` | The most central files, the modules GraphRAG found, and the file list |
| `code_history` | [Git history](#git-history) of a function or line range: the commits that wrote it, with their messages |
| `onboarding_tour` | The [guided tour](#guided-tour) as text: the files to read first and the modules with what each depends on |
| `analyze_impact` | [Change impact analysis](#change-impact-analysis) of a diff or pull request URL |

Every tool takes an optional `repo` (`owner/name`); with one repository indexed it can be left out. The server reads the app's data directory directly, so the web app doesn't need to be running, and it only reads: index and re-index repositories in the web app, and the server picks them up on its next call. `search_code` needs the embedding model the repositories were indexed with (Ollama running, or the Gemini key set); the other tools work without any model.

Add it to Claude Code (run from the repository root after `make install`):

```bash
claude mcp add codebase-intelligence -- "$PWD/.venv/bin/python" "$PWD/backend/run_mcp.py"
```

For Cursor, Claude Desktop and other clients, add the same command to their MCP configuration, for example:

```json
{
  "mcpServers": {
    "codebase-intelligence": {
      "command": "/path/to/Codebase-Intelligence-App/.venv/bin/python",
      "args": ["/path/to/Codebase-Intelligence-App/backend/run_mcp.py"]
    }
  }
}
```

Set `DATA_DIR` in the server's environment if the app keeps its data somewhere other than `backend/data` (the Docker image uses `/data`). Run `make mcp` to start it by hand; it speaks MCP over stdin and stdout.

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
      syntax.py           File outlines (definitions, spans, calls): Python ast + tree-sitter
      chunking.py         Syntax-aware chunking with line ranges and context lines
      graph.py            Import resolution → file dependency graph
      knowledge_graph.py  GraphRAG: symbols, call graph, Louvain communities
      repo_map.py         PageRank over files and symbols → ranked outline of the repository
      paths.py            Which files are tests, docs, examples or type definitions
      community_summaries.py  LLM titles/summaries for communities
      llm.py              Embedder/Generator interfaces + Ollama, Gemini and OpenAI-compatible providers
      conversation.py     Rewrites follow-up questions into standalone ones before retrieval
      query_expansion.py  Guesses likely identifiers for a question (searched with it)
      vector_store.py     ChromaDB (cosine) persistence
      keyword_search.py   BM25 for code identifiers
      retrieval.py        Hybrid search + GraphRAG local and global search
      reranker.py         Optional ONNX cross-encoder reranking (off by default)
      agent.py            Agentic RAG: tools and the research loop (Deep mode)
      generation.py       Prompt building + streamed answers
      registry.py         Persistent repo list and indexing status
      indexer.py          Background indexing pipeline (re-uses unchanged embeddings and summaries)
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
>
> **No GPU, or a small machine?** Answer with a hosted model and keep only the small embedding
> model local (`ollama pull nomic-embed-text`, about 270 MB). Any OpenAI-compatible API works:
>
> ```bash
> # backend/.env — OpenRouter's free models (key from openrouter.ai/keys)
> OPENAI_API_KEY=sk-or-...
> GENERATION_MODEL=google/gemma-4-31b-it:free
> # Groq instead: OPENAI_BASE_URL=https://api.groq.com/openai/v1
> # LM Studio:    OPENAI_BASE_URL=http://localhost:1234/v1
> ```
>
> OpenRouter's free models are limited to 20 requests a minute and 50 a day (1,000 a day once
> you've bought $10 of credits), and the list of free models changes; check
> [openrouter.ai/models](https://openrouter.ai/models?max_price=0). Your code excerpts are sent to
> the provider, so check its data policy before using it on private code.

> **Free cloud models with OpenRouter.** Set `OPENROUTER_API_KEY` in `backend/.env` ([get a free key](https://openrouter.ai/keys)). Answers then come from OpenRouter's free models: by default `openrouter/free`, which picks a free model per request and only chooses tool-capable ones for Deep mode. You can also pin one with `GENERATION_MODEL=<model>:free`. Embeddings stay on local Ollama, so you only need `ollama pull nomic-embed-text`. Free models are rate limited; the app retries on 429, and `OPENROUTER_FALLBACK_MODELS` lists extra `:free` models to try.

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
4. Open **Tour** to see where to start: the files to read first and how the modules depend on each other.
5. Open **Impact** and paste a pull request or a diff to see which functions, tests and modules it affects.
6. Open **Graph** to see the modules GraphRAG found, with their summaries, and how files connect. Click a module to highlight its files. Open **Files** to see how each file was split.

## Configuration

All settings go in `backend/.env` (see `backend/.env.example`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | `auto` | `ollama`, `gemini`, `openai`, or `auto` (Gemini if `GEMINI_API_KEY` is set, an OpenAI-compatible API if `OPENAI_API_KEY` is set, else Ollama) |
| `GENERATION_MODEL` | `qwen2.5-coder:7b` / `gemini-2.5-flash` / `google/gemma-4-31b-it:free` | Answer model |
| `EMBEDDING_MODEL` | `nomic-embed-text` / `gemini-embedding-001` | Embedding model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Where Ollama is running |
| `OLLAMA_NUM_CTX` | `8192` | Context window for answers (lower it if you run out of memory) |
| `OLLAMA_TIMEOUT` | `600` | Seconds to wait for a local answer |
| `OLLAMA_THINK` | unset | `false` turns off the reasoning pass of thinking models such as qwen3 (much faster on CPU); `true` forces it |
| `GEMINI_API_KEY` | — | Use Gemini instead of local models |
| `OPENAI_API_KEY` | — | Answer with an OpenAI-compatible API (OpenRouter, Groq, ...); embeddings stay on Ollama. `OPENROUTER_API_KEY` works too |
| `OPENAI_BASE_URL` | `https://openrouter.ai/api/v1` | The API's base URL |
| `OPENAI_TIMEOUT` | `180` | Seconds to wait for an API answer |
| `OPENAI_FALLBACK_MODELS` | `openrouter/free` on OpenRouter, else none | Comma-separated models tried in order when the main one is rate-limited or failing (`OPENROUTER_FALLBACK_MODELS` works too; `none` turns fallbacks off) |
| `RATE_LIMIT_MAX_WAIT` | `10` | When every model is rate-limited, wait for the API's `Retry-After` if it's at most this many seconds; otherwise report the limit straight away |
| `EMBEDDING_DIMENSIONS` | `768` | Gemini embedding size |
| `GITHUB_TOKEN` | — | Clone private repositories |
| `DATA_DIR` | `data` | Vector store, graphs, repo registry |
| `TOP_K` | `8` | Chunks passed to the model per question |
| `MAX_FILE_BYTES` | `200000` | Skip files larger than this |
| `AUTO_UPDATE_MINUTES` | `30` | How often to check indexed repositories for new commits and re-index them; `0` turns polling off |
| `GITHUB_WEBHOOK_SECRET` | | Secret of a GitHub push webhook pointed at `/api/webhooks/github`; the endpoint is off without it |
| `GIT_HISTORY_COMMITS` | `300` | Commits of git history to keep (commit messages and who last changed each line); `0` turns history off and clones only the latest commit |
| `GRAPH_SUMMARY_LIMIT` | `24` | Modules the LLM summarises while indexing (`0` for faster indexing) |
| `COMMUNITY_TOP_K` | `3` | Module summaries per specific question (`COMMUNITY_TOP_K_BROAD`: `8` for broad ones) |
| `MAX_GRAPH_CHUNKS` | `4` | Code chunks added by walking the call graph |
| `REPO_MAP_CHUNKS` | `4` | Central files' code added for broad questions (`0` = off) |
| `REPO_MAP_FILES` | `12` | Files in the repo map shown to the model for broad questions (`0` = off) |
| `SECONDARY_FILE_WEIGHT` | `0.5` | Down-weights tests, docs and examples unless the question is about them (`1.0` = off) |
| `TYPE_FILE_WEIGHT` | `0.5` | Down-weights type definitions (`types/`, `*.d.ts`, `*.pyi`) unless the question is about types (`1.0` = off) |
| `AGENT_MAX_STEPS` | `6` | Tool calls the Deep mode agent may make per question |
| `RERANKER` | `none` | Cross-encoder that re-orders search results: `minilm`, `mxbai`, `jina` or `bge` (ONNX, downloaded on first use). Off because it lowered recall in the benchmark |
| `EXPAND_QUERIES` | `true` | Let the model guess likely identifiers and search them with the question (one extra model call per question; see [Query expansion](#query-expansion)) |
| `REWRITE_FOLLOWUPS` | `true` | Rewrite follow-up questions into standalone ones before searching (see [Conversations](#conversations)) |
| `HISTORY_TURNS` | `6` | Earlier messages the model sees |

Each repo remembers which embedding model indexed it. If you switch embedding models, the UI asks you to re-index that repo before chatting. Indexing it again does this automatically. Re-index repos indexed before syntax-aware chunking to get the new chunks, symbols and context lines; older indexes keep working until then.

### Troubleshooting

The sidebar footer shows the active provider and model, with a green or red dot. If something is wrong, a banner tells you exactly what, for example:

- *Cannot reach Ollama*: start the Ollama app, or run `ollama serve`.
- *These models are missing. Run: ollama pull …*: run the command shown, then click **Check again**.
- *… is rate-limiting `model`. Try again in about N s*: the API's rate limit (OpenRouter's free models allow about 20 requests a minute and 50 a day without credits). The app first switches to the fallback models (on OpenRouter, `openrouter/free` by default), waits once if the API says the limit lifts within `RATE_LIMIT_MAX_WAIT` seconds, and otherwise tells you instead of retrying silently. Add more `:free` models to `OPENAI_FALLBACK_MODELS` or wait.
- Indexing is slow on CPU: large repos take a while to embed locally. Try a smaller repo first, or use a GPU.

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Active provider and models, and whether they're available (with a fix-it message if not) |
| `GET` | `/api/repos` | List indexed repositories |
| `POST` | `/api/repos` | `{url, force}`: start indexing (returns immediately) |
| `GET` | `/api/repos/{id}` | Status and progress |
| `PATCH` | `/api/repos/{id}` | `{auto_update}`: turn re-indexing on new commits on or off for one repository |
| `POST` | `/api/repos/{id}/check` | Check GitHub for new commits now and re-index if there are any. Returns `reason`: `updated`, `up-to-date`, `busy` or `unreachable` |
| `POST` | `/api/webhooks/github` | GitHub push webhook (signed with `GITHUB_WEBHOOK_SECRET`): re-indexes the pushed repository if its indexed branch moved |
| `DELETE` | `/api/repos/{id}` | Delete an index |
| `GET` | `/api/repos/{id}/files` | Indexed files |
| `GET` | `/api/repos/{id}/chunks?path=` | Chunks for one file |
| `GET` | `/api/repos/{id}/graph` | Dependency graph, each file's module, and the module summaries |
| `GET` | `/api/repos/{id}/history?path=&start=&end=` | The commits that wrote those lines (most lines first, with their messages and GitHub links), how many lines are older than the history window, and the file's recent commits. `available` is false when no history was recorded |
| `GET` | `/api/repos/{id}/tour` | The guided tour: `stops` (files to read first with their key symbols), `modules` (with `layer`, `depends_on`, `used_by`), module `edges`, and the saved `guide` for the indexed commit, if any |
| `POST` | `/api/repos/{id}/tour/guide` | `{refresh}`: NDJSON stream of the written guide as `token` events, then `done` or `error`. Served from the saved copy unless `refresh` is set |
| `POST` | `/api/repos/{id}/impact` | `{diff}` or `{pr_url}`, plus `max_depth` (1-6, default 3) and `explain`: NDJSON stream of one `impact` event with the report (changed symbols, affected callers with their depth, dependent files, tests, modules, risk and reasons), then the model's review as `token` events if `explain` is set, then `done` or `error` |
| `POST` | `/api/repos/{id}/chat` | `{question, history, mode}` (`mode` is `fast` or `deep`; deep also streams a `step` event per tool call): NDJSON stream of `sources` (code chunks and module summaries used), `token`, then `done` or `error` events |

## Benchmark

`backend/evaluation/` measures retrieval and answer quality on pinned open-source repositories (45 questions so far, in Python, TypeScript and Go). It compares embeddings only, hybrid search, GraphRAG, Fast mode and Deep mode. See [backend/evaluation/README.md](backend/evaluation/README.md).

```bash
make eval-retrieval   # retrieval only, no LLM needed
make eval             # retrieval + answers + LLM judge, with your configured models
```

Current retrieval results with `nomic-embed-text`: file recall 64% with embeddings only, 88% with hybrid search + GraphRAG + repo map, and 95% with query expansion (Hit@5 97%, written by a local 3B model). Syntax-aware chunking raised recall on the TypeScript repo from 66% to 72%, and the repo map raised it to 77% and architecture questions from 54% to 100% (only two such questions so far). Across all three repositories, including Go, Fast mode retrieval finds 93% of expected files with the small local MiniLM embeddings (92% on architecture questions). Cross-encoder rerankers were tested and lowered recall, so they are off by default (`RERANKER`).

## Development

```bash
make test   # pytest + vitest
make lint   # ruff + tsc
```

The backend tests use fake providers (including an in-process fake Ollama server) and a local fixture repo, so they need no network, models or API key. CI runs both suites on every push.

## License

MIT, see [LICENSE](LICENSE).
