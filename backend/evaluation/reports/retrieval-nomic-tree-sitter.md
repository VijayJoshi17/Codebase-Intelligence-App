# Benchmark report

- **Date:** 2026-11-26 23:41
- **App commit:** `d084a11`
- **Datasets:** itsdangerous (pallets/itsdangerous@2.2.0), ky (sindresorhus/ky@v2.2.0)
- **Questions:** 30
- **Embeddings:** openai: nomic-embed-text
- **Reranker:** none
- **Chat model:** none (retrieval only)
- **Judge:** none

## Retrieval

Did the system find the files that answer the question? *File recall*: share of expected files found. *Hit@5*: an expected file is among the first 5 distinct files. *MRR*: 1/rank of the first expected file.

| System | What it is | File recall | Hit@5 | MRR | Chunks | Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `vector` | embeddings only | 64% | 70% | 0.58 | 8.0 | 113 ms |
| `hybrid` | vector + keyword (BM25) | 82% | 90% | 0.76 | 8.0 | 123 ms |
| `graphrag` | hybrid + GraphRAG (Fast mode retrieval) | 85% | 90% | 0.76 | 12.1 | 126 ms |

## File recall by dataset

| Dataset | `vector` | `hybrid` | `graphrag` |
| --- | ---: | ---: | ---: |
| itsdangerous | 90% | 95% | 98% |
| ky | 39% | 69% | 72% |

## File recall by question type

| Type | `vector` | `hybrid` | `graphrag` |
| --- | ---: | ---: | ---: |
| locate | 71% | 71% | 71% |
| explain | 75% | 89% | 89% |
| trace | 43% | 86% | 100% |
| architecture | 42% | 54% | 54% |

## Misses

Questions where a system found none of the expected files:

| Question | System | Found instead (top 3) |
| --- | --- | --- |
| ky-01 | `vector` | `readme.md`, `source/core/constants.ts`, `source/types/retry.ts` |
| ky-01 | `hybrid` | `source/core/constants.ts`, `readme.md`, `source/core/Ky.ts` |
| ky-01 | `graphrag` | `source/core/constants.ts`, `readme.md`, `source/core/Ky.ts` |
| ky-02 | `vector` | `readme.md`, `test/retry.ts`, `source/types/retry.ts` |
| ky-03 | `vector` | `readme.md`, `source/types/options.ts`, `source/types/hooks.ts` |
| ky-06 | `vector` | `readme.md`, `source/types/ky.ts`, `source/core/Ky.ts` |
| ky-07 | `vector` | `readme.md`, `source/types/options.ts`, `test-d/method-options.ts` |
| ky-07 | `hybrid` | `source/core/Ky.ts`, `readme.md`, `source/errors/NetworkError.ts` |
| ky-07 | `graphrag` | `source/core/Ky.ts`, `readme.md`, `source/errors/NetworkError.ts` |
| ky-09 | `vector` | `readme.md`, `test/stream.ts`, `source/types/options.ts` |
| ky-11 | `vector` | `readme.md`, `test/hooks.ts`, `source/types/hooks.ts` |
| ky-12 | `vector` | `readme.md`, `test/retry-decisions.ts`, `test/retry.ts` |
| ky-12 | `hybrid` | `readme.md`, `source/types/retry.ts`, `test/retry.ts` |
| ky-12 | `graphrag` | `readme.md`, `source/types/retry.ts`, `test/retry.ts` |
