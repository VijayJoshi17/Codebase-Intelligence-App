# Benchmark report

- **Date:** 2026-11-26 23:11
- **App commit:** `d084a11`
- **Datasets:** itsdangerous (pallets/itsdangerous@2.2.0), ky (sindresorhus/ky@v2.2.0)
- **Questions:** 30
- **Embeddings:** openai: nomic-embed-text
- **Chat model:** none (retrieval only)
- **Judge:** none

## Retrieval

Did the system find the files that answer the question? *File recall*: share of expected files found. *Hit@5*: an expected file is among the first 5 distinct files. *MRR*: 1/rank of the first expected file.

| System | What it is | File recall | Hit@5 | MRR | Chunks | Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `vector` | embeddings only | 66% | 70% | 0.53 | 8.0 | 106 ms |
| `hybrid` | vector + keyword (BM25) | 80% | 83% | 0.75 | 8.0 | 125 ms |
| `graphrag` | hybrid + GraphRAG (Fast mode retrieval) | 82% | 83% | 0.75 | 12.3 | 123 ms |

## File recall by dataset

| Dataset | `vector` | `hybrid` | `graphrag` |
| --- | ---: | ---: | ---: |
| itsdangerous | 93% | 95% | 98% |
| ky | 39% | 66% | 66% |

## File recall by question type

| Type | `vector` | `hybrid` | `graphrag` |
| --- | ---: | ---: | ---: |
| locate | 71% | 71% | 71% |
| explain | 75% | 86% | 86% |
| trace | 50% | 86% | 93% |
| architecture | 42% | 54% | 54% |

## Misses

Questions where a system found none of the expected files:

| Question | System | Found instead (top 3) |
| --- | --- | --- |
| ky-01 | `vector` | `readme.md`, `source/types/options.ts`, `source/types/retry.ts` |
| ky-01 | `hybrid` | `source/core/constants.ts`, `readme.md`, `source/types/retry.ts` |
| ky-01 | `graphrag` | `source/core/constants.ts`, `readme.md`, `source/types/retry.ts` |
| ky-02 | `vector` | `readme.md`, `source/types/retry.ts`, `test/retry.ts` |
| ky-02 | `hybrid` | `test/retry.ts`, `source/types/retry.ts`, `readme.md` |
| ky-02 | `graphrag` | `test/retry.ts`, `source/types/retry.ts`, `readme.md` |
| ky-03 | `vector` | `readme.md`, `source/types/hooks.ts`, `source/types/options.ts` |
| ky-06 | `vector` | `readme.md`, `source/types/ky.ts` |
| ky-07 | `vector` | `readme.md`, `source/types/options.ts`, `source/types/ky.ts` |
| ky-07 | `hybrid` | `source/core/constants.ts`, `source/errors/NetworkError.ts`, `readme.md` |
| ky-07 | `graphrag` | `source/core/constants.ts`, `source/errors/NetworkError.ts`, `readme.md` |
| ky-09 | `vector` | `readme.md`, `test/stream.ts`, `source/types/options.ts` |
| ky-11 | `vector` | `readme.md`, `source/types/hooks.ts` |
| ky-12 | `vector` | `test/retry-decisions.ts`, `readme.md`, `test/retry.ts` |
| ky-12 | `hybrid` | `readme.md`, `source/types/retry.ts`, `source/utils/timeout.ts` |
| ky-12 | `graphrag` | `readme.md`, `source/types/retry.ts`, `source/utils/timeout.ts` |
