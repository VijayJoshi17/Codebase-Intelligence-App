# Benchmark report

- **Date:** 2026-11-26 07:00
- **App commit:** `6a09d83`
- **Datasets:** itsdangerous (pallets/itsdangerous@2.2.0), ky (sindresorhus/ky@v2.2.0)
- **Questions:** 30
- **Embeddings:** all-MiniLM-L6-v2 (local ONNX)
- **Chat model:** none (retrieval only)
- **Judge:** none

## Retrieval

Did the system find the files that answer the question? *File recall*: share of expected files found. *Hit@5*: an expected file is among the first 5 distinct files. *MRR*: 1/rank of the first expected file.

| System | What it is | File recall | Hit@5 | MRR | Chunks | Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `vector` | embeddings only | 64% | 77% | 0.55 | 8.0 | 31 ms |
| `hybrid` | vector + keyword (BM25) | 81% | 87% | 0.74 | 8.0 | 36 ms |
| `graphrag` | hybrid + GraphRAG (Fast mode retrieval) | 84% | 87% | 0.74 | 12.3 | 29 ms |

## File recall by dataset

| Dataset | `vector` | `hybrid` | `graphrag` |
| --- | ---: | ---: | ---: |
| itsdangerous | 92% | 92% | 98% |
| ky | 37% | 70% | 70% |

## File recall by question type

| Type | `vector` | `hybrid` | `graphrag` |
| --- | ---: | ---: | ---: |
| locate | 50% | 71% | 71% |
| explain | 82% | 93% | 93% |
| trace | 57% | 86% | 93% |
| architecture | 12% | 12% | 38% |

## Misses

Questions where a system found none of the expected files:

| Question | System | Found instead (top 3) |
| --- | --- | --- |
| ky-01 | `vector` | `source/types/options.ts`, `readme.md`, `source/core/retry-timing.ts` |
| ky-01 | `hybrid` | `source/core/Ky.ts`, `source/types/retry.ts`, `source/types/options.ts` |
| ky-01 | `graphrag` | `source/core/Ky.ts`, `source/types/retry.ts`, `source/types/options.ts` |
| ky-06 | `vector` | `source/types/ky.ts`, `readme.md`, `source/types/options.ts` |
| ky-07 | `vector` | `source/types/options.ts`, `readme.md`, `test-d/method-options.ts` |
| ky-07 | `hybrid` | `source/types/options.ts`, `source/core/constants.ts`, `source/types/ResponsePromise.ts` |
| ky-07 | `graphrag` | `source/types/options.ts`, `source/core/constants.ts`, `source/types/ResponsePromise.ts` |
| ky-09 | `vector` | `readme.md`, `source/types/options.ts`, `test/stream.ts` |
| ky-11 | `vector` | `readme.md`, `test/hooks.ts`, `source/core/constants.ts` |
| ky-13 | `vector` | `source/types/options.ts`, `readme.md`, `source/errors/HTTPError.ts` |
| ky-14 | `vector` | `readme.md`, `source/types/options.ts` |
| ky-14 | `hybrid` | `source/errors/ForceRetryError.ts`, `source/errors/HTTPError.ts`, `source/core/constants.ts` |
| ky-14 | `graphrag` | `source/errors/ForceRetryError.ts`, `source/errors/HTTPError.ts`, `source/core/constants.ts` |
