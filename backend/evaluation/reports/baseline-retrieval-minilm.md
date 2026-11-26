# Benchmark report

- **Date:** 2026-11-26 09:52
- **App commit:** `7ea4a09`
- **Datasets:** itsdangerous (pallets/itsdangerous@2.2.0), ky (sindresorhus/ky@v2.2.0)
- **Questions:** 30
- **Embeddings:** all-MiniLM-L6-v2 (local ONNX)
- **Chat model:** none (retrieval only)
- **Judge:** none

## Retrieval

Did the system find the files that answer the question? *File recall*: share of expected files found. *Hit@5*: an expected file is among the first 5 distinct files. *MRR*: 1/rank of the first expected file.

| System | What it is | File recall | Hit@5 | MRR | Chunks | Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `vector` | embeddings only | 64% | 77% | 0.55 | 8.0 | 117 ms |
| `hybrid` | vector + keyword (BM25) | 84% | 90% | 0.82 | 8.0 | 36 ms |
| `graphrag` | hybrid + GraphRAG (Fast mode retrieval) | 87% | 90% | 0.82 | 12.4 | 32 ms |

## File recall by dataset

| Dataset | `vector` | `hybrid` | `graphrag` |
| --- | ---: | ---: | ---: |
| itsdangerous | 92% | 92% | 98% |
| ky | 37% | 76% | 76% |

## File recall by question type

| Type | `vector` | `hybrid` | `graphrag` |
| --- | ---: | ---: | ---: |
| locate | 50% | 71% | 71% |
| explain | 82% | 93% | 93% |
| trace | 57% | 93% | 100% |
| architecture | 12% | 29% | 54% |

## Misses

Questions where a system found none of the expected files:

| Question | System | Found instead (top 3) |
| --- | --- | --- |
| ky-01 | `vector` | `source/types/options.ts`, `readme.md`, `source/core/retry-timing.ts` |
| ky-01 | `hybrid` | `source/core/Ky.ts`, `source/core/retry-timing.ts`, `source/core/constants.ts` |
| ky-01 | `graphrag` | `source/core/Ky.ts`, `source/core/retry-timing.ts`, `source/core/constants.ts` |
| ky-06 | `vector` | `source/types/ky.ts`, `readme.md`, `source/types/options.ts` |
| ky-07 | `vector` | `source/types/options.ts`, `readme.md`, `test-d/method-options.ts` |
| ky-07 | `hybrid` | `source/core/constants.ts`, `source/errors/NetworkError.ts`, `source/utils/options.ts` |
| ky-07 | `graphrag` | `source/core/constants.ts`, `source/errors/NetworkError.ts`, `source/utils/options.ts` |
| ky-09 | `vector` | `readme.md`, `source/types/options.ts`, `test/stream.ts` |
| ky-11 | `vector` | `readme.md`, `test/hooks.ts`, `source/core/constants.ts` |
| ky-13 | `vector` | `source/types/options.ts`, `readme.md`, `source/errors/HTTPError.ts` |
| ky-14 | `vector` | `readme.md`, `source/types/options.ts` |
