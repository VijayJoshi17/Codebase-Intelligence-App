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
than tuned optima, and re-check with new datasets.

### Larger local models

The same 30 questions with three chat models, all graded by `llama3.1:8b` so no model grades
itself. Full tables are in
[`reports/model-comparison-ollama-cpu.md`](reports/model-comparison-ollama-cpu.md).

| Model | Judge (Fast / Deep) | Key terms (Fast) | Cited expected files (Deep) | Seconds per answer (Fast) |
| --- | ---: | ---: | ---: | ---: |
| `qwen2.5-coder:3b` | 82% / 83% | 65% | 17% | 45 |
| `qwen2.5-coder:7b` | 88% / 87% | 77% | 51% | 103 |
| `qwen3:8b` | 83% / 87% | 83% | 44% | 175 |

Bigger models are clearly better, and on CPU `qwen2.5-coder:7b` is the best balance. Deep mode
didn't help with any of them: the larger models answered from the starting search without using
the agent's tools, so the agent prompt is the next thing to improve.

To compare models yourself, run each with `--no-judge`, then grade them all with one judge:

```bash
GENERATION_MODEL=qwen2.5-coder:7b python -m evaluation --no-judge --out reports/7b
python -m evaluation --regrade reports/7b/*.json reports/3b/*.json --judge-model llama3.1:8b
```
