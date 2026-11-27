# Benchmark report

- **Date:** 2026-11-27 09:35
- **App commit:** `a3fa4eb`
- **Datasets:** chi (go-chi/chi@v5.5.0), itsdangerous (pallets/itsdangerous@2.2.0), ky (sindresorhus/ky@v2.2.0)
- **Questions:** 45
- **Embeddings:** all-MiniLM-L6-v2 (local ONNX)
- **Reranker:** none
- **Query expansion:** off
- **Chat model:** none (retrieval only)
- **Judge:** none

## Retrieval

Did the system find the files that answer the question? *File recall*: share of expected files found. *Hit@5*: an expected file is among the first 5 distinct files. *MRR*: 1/rank of the first expected file.

| System | What it is | File recall | Hit@5 | MRR | Chunks | Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `vector` | embeddings only | 65% | 80% | 0.61 | 8.0 | 92 ms |
| `hybrid` | vector + keyword (BM25) | 81% | 91% | 0.79 | 8.0 | 124 ms |
| `graphrag` | hybrid + GraphRAG (Fast mode retrieval) | 93% | 93% | 0.80 | 12.9 | 111 ms |

## File recall by dataset

| Dataset | `vector` | `hybrid` | `graphrag` |
| --- | ---: | ---: | ---: |
| chi | 52% | 69% | 91% |
| itsdangerous | 92% | 92% | 100% |
| ky | 52% | 82% | 87% |

## File recall by question type

| Type | `vector` | `hybrid` | `graphrag` |
| --- | ---: | ---: | ---: |
| locate | 71% | 88% | 92% |
| explain | 71% | 84% | 89% |
| trace | 65% | 90% | 100% |
| architecture | 23% | 23% | 92% |

## Misses

Questions where a system found none of the expected files:

| Question | System | Found instead (top 3) |
| --- | --- | --- |
| chi-03 | `vector` | `CHANGELOG.md`, `chi.go`, `_examples/custom-method/main.go` |
| chi-07 | `vector` | `CHANGELOG.md`, `middleware/route_headers.go`, `README.md` |
| chi-07 | `hybrid` | `middleware/route_headers.go`, `chi.go`, `context.go` |
| chi-07 | `graphrag` | `middleware/route_headers.go`, `chi.go`, `context.go` |
| chi-09 | `vector` | `CHANGELOG.md`, `_examples/rest/routes.md`, `context.go` |
| chi-10 | `vector` | `README.md`, `CHANGELOG.md`, `middleware/middleware.go` |
| chi-10 | `hybrid` | `chi.go`, `middleware/middleware.go`, `mux.go` |
| chi-14 | `vector` | `README.md`, `_examples/versions/presenter/v2/article.go`, `CHANGELOG.md` |
| chi-14 | `hybrid` | `middleware/recoverer.go`, `middleware/nocache.go`, `middleware/realip.go` |
| ky-01 | `vector` | `source/types/options.ts`, `readme.md`, `source/core/constants.ts` |
| ky-07 | `vector` | `source/types/options.ts`, `readme.md`, `test-d/method-options.ts` |
| ky-07 | `hybrid` | `source/core/constants.ts`, `source/errors/NetworkError.ts`, `source/utils/options.ts` |
| ky-07 | `graphrag` | `source/core/constants.ts`, `source/errors/NetworkError.ts`, `source/utils/options.ts` |
| ky-09 | `vector` | `readme.md`, `test/stream.ts`, `source/types/options.ts` |
| ky-11 | `vector` | `readme.md`, `test/hooks.ts` |
