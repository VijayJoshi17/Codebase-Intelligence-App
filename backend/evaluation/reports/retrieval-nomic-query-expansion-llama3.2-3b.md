# Benchmark report

- **Date:** 2026-11-27 01:08
- **App commit:** `2938f56`
- **Datasets:** itsdangerous (pallets/itsdangerous@2.2.0), ky (sindresorhus/ky@v2.2.0)
- **Questions:** 30
- **Embeddings:** ollama: nomic-embed-text
- **Reranker:** none
- **Query expansion:** ollama: llama3.2:3b
- **Chat model:** none (retrieval only)
- **Judge:** none

## Retrieval

Did the system find the files that answer the question? *File recall*: share of expected files found. *Hit@5*: an expected file is among the first 5 distinct files. *MRR*: 1/rank of the first expected file.

| System | What it is | File recall | Hit@5 | MRR | Chunks | Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `vector` | embeddings only | 64% | 70% | 0.58 | 8.0 | 233 ms |
| `hybrid` | vector + keyword (BM25) | 82% | 90% | 0.76 | 8.0 | 91 ms |
| `graphrag` | hybrid + GraphRAG (Fast mode retrieval) | 95% | 97% | 0.84 | 12.3 | 8.2 s |

## File recall by dataset

| Dataset | `vector` | `hybrid` | `graphrag` |
| --- | ---: | ---: | ---: |
| itsdangerous | 90% | 95% | 100% |
| ky | 39% | 69% | 90% |

## File recall by question type

| Type | `vector` | `hybrid` | `graphrag` |
| --- | ---: | ---: | ---: |
| locate | 71% | 71% | 86% |
| explain | 75% | 89% | 96% |
| trace | 43% | 86% | 100% |
| architecture | 42% | 54% | 100% |

## Misses

Questions where a system found none of the expected files:

| Question | System | Found instead (top 3) |
| --- | --- | --- |
| ky-01 | `vector` | `readme.md`, `source/core/constants.ts`, `source/types/retry.ts` |
| ky-01 | `hybrid` | `source/core/constants.ts`, `readme.md`, `source/core/Ky.ts` |
| ky-02 | `vector` | `readme.md`, `test/retry.ts`, `source/types/retry.ts` |
| ky-03 | `vector` | `readme.md`, `source/types/options.ts`, `source/types/hooks.ts` |
| ky-06 | `vector` | `readme.md`, `source/types/ky.ts`, `source/core/Ky.ts` |
| ky-07 | `vector` | `readme.md`, `source/types/options.ts`, `test-d/method-options.ts` |
| ky-07 | `hybrid` | `source/core/Ky.ts`, `readme.md`, `source/errors/NetworkError.ts` |
| ky-07 | `graphrag` | `readme.md`, `source/core/Ky.ts`, `package.json` |
| ky-09 | `vector` | `readme.md`, `test/stream.ts`, `source/types/options.ts` |
| ky-11 | `vector` | `readme.md`, `test/hooks.ts`, `source/types/hooks.ts` |
| ky-12 | `vector` | `readme.md`, `test/retry-decisions.ts`, `test/retry.ts` |
| ky-12 | `hybrid` | `readme.md`, `source/types/retry.ts`, `test/retry.ts` |
