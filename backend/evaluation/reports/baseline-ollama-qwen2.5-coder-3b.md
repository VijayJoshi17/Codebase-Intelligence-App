# Benchmark report

- **Date:** 2026-11-26 09:35
- **App commit:** `7ea4a09`
- **Datasets:** itsdangerous (pallets/itsdangerous@2.2.0), ky (sindresorhus/ky@v2.2.0)
- **Questions:** 30
- **Embeddings:** ollama: nomic-embed-text
- **Chat model:** ollama: qwen2.5-coder:3b
- **Judge:** ollama: qwen2.5-coder:3b

## Retrieval

Did the system find the files that answer the question? *File recall*: share of expected files found. *Hit@5*: an expected file is among the first 5 distinct files. *MRR*: 1/rank of the first expected file.

| System | What it is | File recall | Hit@5 | MRR | Chunks | Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `vector` | embeddings only | 66% | 70% | 0.53 | 8.0 | 182 ms |
| `hybrid` | vector + keyword (BM25) | 80% | 80% | 0.69 | 8.0 | 68 ms |
| `graphrag` | hybrid + GraphRAG (Fast mode retrieval) | 82% | 80% | 0.69 | 11.9 | 55 ms |
| `fast` | Fast mode: GraphRAG retrieval + one answer | 82% | 80% | 0.69 | 11.9 | 44.6 s |
| `deep` | Deep mode: agent researches, then answers | 77% | 80% | 0.67 | 9.2 | 68.6 s |

## Answers

*Judge*: LLM grade against the reference answer (100% correct, 50% partly correct, 0% wrong). *Key terms*: share of must-mention terms present. *Cited expected files*: share of expected files the answer cites (with or without line numbers). *Invalid citations*: citations to a missing file or past the end of a file.

| System | Judge | Key terms | Cited expected files | Invalid citations | Tool steps | Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fast` | 62% | 65% | 21% | 0 | – | 44.6s |
| `deep` | 50% | 61% | 17% | 0 | 2.1 | 68.6s |

## File recall by dataset

| Dataset | `vector` | `hybrid` | `graphrag` | `fast` | `deep` |
| --- | ---: | ---: | ---: | ---: | ---: |
| itsdangerous | 93% | 95% | 98% | 98% | 90% |
| ky | 39% | 66% | 66% | 66% | 63% |

## File recall by question type

| Type | `vector` | `hybrid` | `graphrag` | `fast` | `deep` |
| --- | ---: | ---: | ---: | ---: | ---: |
| locate | 71% | 71% | 71% | 71% | 71% |
| explain | 75% | 86% | 86% | 86% | 82% |
| trace | 50% | 86% | 93% | 93% | 86% |
| architecture | 42% | 54% | 54% | 54% | 25% |

## Misses

Questions where a system found none of the expected files:

| Question | System | Found instead (top 3) |
| --- | --- | --- |
| ky-01 | `vector` | `readme.md`, `source/types/options.ts`, `source/types/retry.ts` |
| ky-01 | `hybrid` | `source/types/retry.ts`, `source/core/constants.ts`, `source/types/options.ts` |
| ky-01 | `graphrag` | `source/types/retry.ts`, `source/core/constants.ts`, `source/types/options.ts` |
| ky-01 | `fast` | `source/types/retry.ts`, `source/core/constants.ts`, `source/types/options.ts` |
| ky-01 | `deep` | `source/types/options.ts`, `source/types/retry.ts`, `source/core/constants.ts` |
| ky-02 | `vector` | `readme.md`, `source/types/retry.ts`, `test/retry.ts` |
| ky-02 | `hybrid` | `source/types/retry.ts`, `test/retry.ts`, `readme.md` |
| ky-02 | `graphrag` | `source/types/retry.ts`, `test/retry.ts`, `readme.md` |
| ky-02 | `fast` | `source/types/retry.ts`, `test/retry.ts`, `readme.md` |
| ky-02 | `deep` | `source/types/retry.ts`, `test/retry.ts`, `readme.md` |
| ky-03 | `vector` | `readme.md`, `source/types/hooks.ts`, `source/types/options.ts` |
| ky-06 | `vector` | `readme.md`, `source/types/ky.ts` |
| ky-07 | `vector` | `readme.md`, `source/types/options.ts`, `source/types/ky.ts` |
| ky-07 | `hybrid` | `source/core/constants.ts`, `source/types/options.ts`, `source/types/ky.ts` |
| ky-07 | `graphrag` | `source/core/constants.ts`, `source/types/options.ts`, `source/types/ky.ts` |
| ky-07 | `fast` | `source/core/constants.ts`, `source/types/options.ts`, `source/types/ky.ts` |
| ky-07 | `deep` | `source/types/ky.ts`, `source/core/constants.ts`, `source/types/options.ts` |
| ky-09 | `vector` | `readme.md`, `test/stream.ts`, `source/types/options.ts` |
| ky-11 | `vector` | `readme.md`, `source/types/hooks.ts` |
| ky-12 | `vector` | `test/retry-decisions.ts`, `readme.md`, `test/retry.ts` |
| ky-12 | `hybrid` | `source/types/retry.ts`, `source/types/options.ts`, `readme.md` |
| ky-12 | `graphrag` | `source/types/retry.ts`, `source/types/options.ts`, `readme.md` |
| ky-12 | `fast` | `source/types/retry.ts`, `source/types/options.ts`, `readme.md` |
| ky-12 | `deep` | `source/types/retry.ts`, `source/types/options.ts`, `readme.md` |
| ky-14 | `deep` | `source/errors/ForceRetryError.ts`, `source/errors/HTTPError.ts`, `source/core/constants.ts` |
