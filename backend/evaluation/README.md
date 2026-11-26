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

Questions cover four kinds: *locate* (where is X), *explain* (how does X work), *trace* (what
happens when, across functions) and *architecture* (how is the project organised). Each lists
the files that answer it, a reference answer written from the source at that version, and key
terms. To add a dataset, copy one of the JSON files in `datasets/`, pin a tag, and run
`python -m evaluation --datasets yourfile.json`.

## Results so far

Retrieval only, with the local all-MiniLM-L6-v2 embeddings (`make eval-retrieval`). The full
report is in [`reports/baseline-retrieval-minilm.md`](reports/baseline-retrieval-minilm.md).

| System | File recall | Hit@5 | MRR |
| --- | ---: | ---: | ---: |
| `vector` | 64% | 77% | 0.55 |
| `hybrid` | 81% | 87% | 0.74 |
| `graphrag` | 84% | 87% | 0.74 |

The first run showed test files and the README crowding out source code in ky (43% recall). Down-weighting
tests, docs and examples unless the question asks for them (`SECONDARY_FILE_WEIGHT`, default 0.5)
raised ky to 70% and overall `graphrag` recall from 70% to 84%, with no loss on itsdangerous.
That value was chosen on these same 30 questions, so treat it as a sensible default rather than a
tuned optimum, and re-check with new datasets.

Answer quality (`fast` vs `deep`, judged) needs a chat model, so run `make eval` with Ollama or
Gemini configured to fill in that half.
