# Benchmark

Measures how well the app finds the right code and answers questions about it, on real open-source
repositories pinned to exact versions.

## Run it

From `backend/` (with the virtual environment active, or via `make` from the project root):

```bash
# Retrieval only, no Ollama or API key needed (downloads an 80 MB local embedding model once)
python -m evaluation --retrieval-only --embedder minilm      # make eval-retrieval

# Everything, with the configured Ollama or Gemini models: retrieval, answers, LLM judge
python -m evaluation                                         # make eval

# Options
python -m evaluation --datasets ky --systems graphrag,deep --limit 5
python -m evaluation --retrieval-only --expand   # retrieval with query expansion (needs the chat model)
python -m evaluation --help
```

Each run writes a Markdown report and the raw JSON to `evaluation/reports/`. Indexes for the
benchmark repositories live in `evaluation/.data/` (separate from the app's data) and are reused
between runs; pass `--reindex` after changing indexing code.

## What is compared

| System | What it does | Needs an LLM |
| --- | --- | --- |
| `vector` | Embedding search only (how the original app worked) | no |
| `hybrid` | Embeddings + BM25 keyword search, fused | no |
| `graphrag` | Hybrid + GraphRAG local/global search + import neighbours (Fast mode's retrieval) | no |
| `fast` | Fast mode: `graphrag` retrieval, then one answer | yes |
| `deep` | Deep mode: the agent researches with tools, then answers | yes |

## Metrics

**Retrieval** (all systems):
- **File recall**: share of the question's expected files that were retrieved.
- **Hit@5**: whether an expected file is among the first 5 distinct files.
- **MRR**: 1 / rank of the first expected file (1.0 means it came first).

**Answers** (`fast`, `deep`):
- **Judge**: an LLM grades the answer against the reference answer (correct, partly correct or wrong).
- **Key terms**: share of the question's must-mention terms in the answer. A cheap check that needs no judge.
- **Cited expected files**: share of expected files the answer cites as `path:start-end`.
- **Invalid citations**: citations to a file that doesn't exist or lines past its end, a hallucination signal.
- **Tool steps** (Deep mode) and **latency**.

The judge uses the same model as the answers by default, which tends to be lenient with its own
answers. For a stricter grade, run the judge with a stronger model (for example Gemini) by
setting `LLM_PROVIDER`/`GENERATION_MODEL` for a separate run.

## Datasets

| Dataset | Repository | Language | Questions |
| --- | --- | --- | --- |
| `itsdangerous` | pallets/itsdangerous @ 2.2.0 | Python | 15 |
| `ky` | sindresorhus/ky @ v2.2.0 | TypeScript | 15 |
| `chi` | go-chi/chi @ v5.5.0 | Go | 15 |

Questions cover four kinds: *locate* (where is X), *explain* (how does X work), *trace* (what
happens when, across functions) and *architecture* (how is the project organised). Each lists
the files that answer it, a reference answer written from the source at that version, and key
terms. To add a dataset, copy one of the JSON files in `datasets/`, pin a tag, and run
`python -m evaluation --datasets yourfile.json`.

Retrieval-only runs need no LLM: query expansion, which is on in the app by default, is used in a
retrieval-only run only with `--expand`. Full runs (with `fast`/`deep`) follow `EXPAND_QUERIES`.

## Results so far

### Three datasets, local MiniLM embeddings

The `chi` dataset (Go) was added to check that the defaults chosen on the first two repositories
hold up on code they weren't tuned on. Its 15 questions have more locate (5) and architecture (2)
questions than the first two sets, since those were the weakest kinds. Retrieval only, local
MiniLM embeddings, no query expansion. Report:
[`retrieval-minilm-3-datasets.md`](reports/retrieval-minilm-3-datasets.md).

| `graphrag` (Fast mode retrieval) | File recall | Hit@5 | MRR | chi | itsdangerous | ky | architecture |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First run | 92% | 91% | 0.78 | 89% | 100% | 87% | 83% |
| `_examples/` and `testdata/` treated as examples/tests | **93%** | **93%** | **0.80** | **91%** | 100% | 87% | **92%** |

On chi, GraphRAG retrieval found 91% of expected files against 52% for embeddings alone and 69%
for hybrid search, so the graph layers carry over to a language none of the tuning used. The
first run also found a bug the earlier datasets couldn't: chi keeps its example programs in
`_examples/`, which the test/docs/examples rule didn't match (it only knew `examples/`), so example
code crowded out the router in four questions and skewed the repo map. Folder names may now
start with an underscore, and Go's `testdata/` counts as test data.

Still missed: chi-07 ("how is a route parameter with a regular expression matched?"), where the
code says `regexp`/`rex` rather than "regular expression", and ky-07. Both are the vocabulary gaps
query expansion is for; it couldn't be measured on chi yet because no chat model was available
when this ran.

### Locate questions: constants, name boost, query expansion

Same setup, on the repo-map index. Reports:
[`retrieval-nomic-query-expansion-llama3.2-3b.md`](reports/retrieval-nomic-query-expansion-llama3.2-3b.md).

| `graphrag` (Fast mode retrieval) | File recall | Hit@5 | MRR | locate | explain | ky |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repo map | 88% | 90% | 0.76 | 71% | 89% | 77% |
| + constants as symbols, "uses" edges, name boost | 88% | 90% | 0.76 | 71% | 89% | 77% |
| + query expansion (`llama3.2:3b`) | **95%** | **97%** | **0.84** | **86%** | **96%** | **90%** |

What happened along the way:

- The two locate misses were vocabulary gaps. ky-01 ("default retry settings") is answered by
  `const defaultRetryOptions = {...}`, which chunking had split into three pieces because an arrow
  function inside the object was treated as a top-level function. Top-level constants are now
  definitions kept whole, linked to the code that uses them. That is more correct, but on its own
  it didn't change any score: "default" and "retry" are among ky's most common words, and the
  constant still ranked 13th in keyword search even with its name counted three times.
- The first version also made every top-level `const` in ky's type tests (`test-d/`) its own tiny
  chunk (59 to 121 chunks), and BM25's preference for short documents let them crowd out code
  (recall 88% to 85%). Constants in tests, docs and examples now stay part of the surrounding code.
- Query expansion closed most of the gap. With hand-written terms the expected files ranked 1st and
  3rd; with real guesses from a 3B model, ky-01, ky-02 and ky-12 found their files. ky-07
  ("shortcut methods like ky.get") is still missed: the model's terms were too generic to reach
  `createInstance`'s loop over `requestMethods`. A few questions found the same files with the best
  one ranked lower.
- The `hybrid` row of the report doesn't change because that system calls plain search, which
  doesn't expand; expansion applies to Fast mode's retrieval (`graphrag`) and the agent's first
  search. Latency rose from about 0.1 s to 8 s per question with the 3B model on CPU.

### Repo map, `nomic-embed-text`

Same setup as below, after adding the repo map (central files' code and a ranked outline for
broad questions; see "Repo map" in the main README). Report:
[`retrieval-nomic-repo-map.md`](reports/retrieval-nomic-repo-map.md).

| `graphrag` (Fast mode retrieval) | File recall | Hit@5 | MRR | ky | itsdangerous | architecture |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tree-sitter chunking | 85% | 90% | 0.76 | 72% | 98% | 54% |
| + repo map | **88%** | 90% | 0.76 | **77%** | **100%** | **100%** |

Locate, explain and trace questions were unchanged. Ranking files by PageRank alone put tiny
modules everything imports first (`exc.py`, `utils/is.ts`); combining "depended on" with "uses
other parts" (geometric mean), weighting by code size and boosting entry points put
`signer.py`/`serializer.py`/`timed.py` and `Ky.ts`/`merge.ts`/`index.ts` on top, which are the
expected files of the two architecture questions. Those weights were chosen while looking at these
two repositories, and there are only two architecture questions, so the 100% is optimistic; more
architecture questions on other repositories are needed to confirm it.

This run re-indexed both repositories with incremental re-indexing: the whole benchmark, including
re-indexing, took 27 seconds instead of about 15 minutes.

### Syntax-aware chunking and rerankers, `nomic-embed-text`

Retrieval only, with the real local embedding model (`--embedder provider`, Ollama
`nomic-embed-text`). Before: line-pattern chunking for non-Python code. After: tree-sitter
outlines for every language, with context lines (see "How code is chunked" in the main README).
Reports: [`retrieval-nomic-before-tree-sitter.md`](reports/retrieval-nomic-before-tree-sitter.md),
[`retrieval-nomic-tree-sitter.md`](reports/retrieval-nomic-tree-sitter.md).

| `graphrag` (Fast mode retrieval) | File recall | Hit@5 | MRR | ky recall | itsdangerous recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before (line patterns) | 82% | 83% | 0.75 | 66% | 98% |
| After (tree-sitter + context lines) | **85%** | **90%** | **0.76** | **72%** | 98% |

The first tree-sitter run was *worse* (80% recall): helpers defined inside test callbacks
(`test('...', t => { const fetch = () => ... })`) were treated as top-level functions, which cut
ky's test files from 753 into 2,222 fragments that crowded out the source. Definitions are no
longer collected inside anonymous functions or closures, and a regression test covers it.

**Rerankers did not help.** On the same index, re-ordering the 25 fused candidates with a
cross-encoder (`RERANKER=...`) lowered recall every time:

| Reranker | File recall | Hit@5 | MRR | ky recall | Latency (CPU) |
| --- | ---: | ---: | ---: | ---: | ---: |
| none (default) | **85%** | **90%** | 0.76 | **72%** | 0.13 s |
| `jina` (jina-reranker-v2, int8, trained with code) | 80% | 83% | **0.78** | 61% | 17.7 s |
| `mxbai` (mxbai-rerank-xsmall, quantized) | 78% | 83% | 0.65 | 58% | 11.1 s |
| `minilm` (ms-marco-MiniLM-L6) | 75% | 77% | 0.68 | 51% | 3.5 s |

These models judge text relevance, so they favour the README, tests and type files that repeat
the question's words over the implementation that answers it, undoing the down-weighting those
files get. `jina` slightly improved the rank of the first hit but lost files overall. Latency was
measured while Ollama shared the CPU, so it is pessimistic, but even several times faster none
would be worth it. Reranking therefore stays off; the option remains for experiments with other
models or repositories.

### Retrieval, local MiniLM embeddings

From `make eval-retrieval`, which needs no Ollama or API key. The full report is in
[`reports/baseline-retrieval-minilm.md`](reports/baseline-retrieval-minilm.md).

| System | File recall | Hit@5 | MRR |
| --- | ---: | ---: | ---: |
| `vector` | 64% | 77% | 0.55 |
| `hybrid` | 84% | 90% | 0.82 |
| `graphrag` | 87% | 90% | 0.82 |

Two fixes came out of these runs:

- **Tests, docs and examples crowded out source code.** In ky, test files and the README took
  the top results (43% recall). Down-weighting them unless the question asks for them
  (`SECONDARY_FILE_WEIGHT`, default 0.5) raised overall `graphrag` recall from 70% to 84%.
- **Type definitions outranked implementations.** `source/types/*.ts` repeats the names and doc
  comments of every option, so "how does retry work" found the types, not the code.
  Down-weighting type files unless the question is about types (`TYPE_FILE_WEIGHT`, default 0.5)
  raised `graphrag` recall to 87% and MRR from 0.74 to 0.82. With the real `nomic-embed-text`
  embeddings, weights of 1.0, 0.7, 0.5 and 0.3 gave MRR 0.69, 0.71, 0.75 and 0.75; at 0.3
  recall started to fall, so the default is 0.5.

### Full run with a local 3B model

All 30 questions, run on CPU with Ollama (`nomic-embed-text` for search,
`qwen2.5-coder:3b` for answers and for judging), before the type-file fix. The full report is in
[`reports/baseline-ollama-qwen2.5-coder-3b.md`](reports/baseline-ollama-qwen2.5-coder-3b.md).

| System | File recall | MRR | Judge | Latency |
| --- | ---: | ---: | ---: | ---: |
| `vector` | 66% | 0.53 | – | 0.2 s |
| `hybrid` | 80% | 0.69 | – | 0.07 s |
| `graphrag` | 82% | 0.69 | – | 0.06 s |
| `fast` | 82% | 0.69 | 62% | 45 s |
| `deep` | 77% | 0.67 | 50% | 69 s |

What it shows:

- **Fast mode beats Deep mode with a 3B model.** The small model isn't a good enough agent
  to improve on the search it starts from, and Deep mode is weakest on architecture questions.
  Use Fast mode with small local models; Deep mode is meant for stronger models.
- **Small models rarely cite.** None of the 60 answers used `path:start-end` citations, and about
  one in five named a file at all. Bare file paths now count as citations, and the app links them
  to the excerpt the answer was given.
- **Four ky questions are missed by every system.** Each is a word mismatch the small embedding
  model doesn't bridge: "default retry settings" is `defaultRetryOptions` in
  `utils/normalize.ts`, and "shortcut methods like ky.get" are made by a loop over
  `requestMethods` in `index.ts`.
- **The judge is the same 3B model**, so treat answer scores as rough.

Both weights were chosen on these same 30 questions, so treat them as sensible defaults rather
than tuned optima, and re-check with new datasets. A run with a stronger chat model (Gemini or a
larger local model) is still to do; that is where Deep mode should pull ahead.
