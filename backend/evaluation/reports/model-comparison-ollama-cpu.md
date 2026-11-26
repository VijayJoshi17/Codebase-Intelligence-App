# Chat model comparison (local, CPU)

- **Date:** 2026-11-26
- **App commit:** `7ea4a09` (before `TYPE_FILE_WEIGHT`; all runs used `TYPE_FILE_WEIGHT=1.0` so search was identical)
- **Datasets:** itsdangerous (pallets/itsdangerous@2.2.0), ky (sindresorhus/ky@v2.2.0), 30 questions
- **Search:** the same index for every model (`nomic-embed-text`, community summaries by `qwen2.5-coder:3b`)
- **Judge:** `llama3.1:8b` for every model, so no model grades its own answers
- **Machine:** 4 CPU cores, 15 GB RAM, no GPU. `qwen3:8b` ran with `OLLAMA_THINK=false`

Only the chat model changes between rows, so file recall is the same for each mode.

| Model | Mode | Judge | Key terms | Cited expected files | File recall | Latency | n |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5-coder:3b` | fast | 82% | 65% | 21% | 82% | 45s | 30 |
| `qwen2.5-coder:3b` | deep | 83% | 61% | 17% | 77% | 69s | 30 |
| `qwen2.5-coder:7b` | fast | 88% | 77% | 29% | 82% | 103s | 30 |
| `qwen2.5-coder:7b` | deep | 87% | 73% | 51% | 77% | 145s | 30 |
| `qwen3:8b` | fast | 83% | 83% | 41% | 82% | 175s | 30 |
| `qwen3:8b` | deep | 87% | 79% | 44% | 77% | 200s | 30 |

*Judge*: `llama3.1:8b` grade against the reference answer (100% correct, 50% partly, 0% wrong).
*Key terms*: share of must-mention terms in the answer. *Cited expected files*: share of the
expected files the answer cites, with or without line numbers. *Latency*: seconds per answer on
this CPU.

## Judge score by question type

| Model | Mode | locate | explain | trace | architecture |
| --- | --- | ---: | ---: | ---: | ---: |
| `qwen2.5-coder:3b` | fast | 71% | 86% | 93% | 50% |
| `qwen2.5-coder:3b` | deep | 79% | 89% | 86% | 50% |
| `qwen2.5-coder:7b` | fast | 71% | 100% | 100% | 25% |
| `qwen2.5-coder:7b` | deep | 71% | 93% | 93% | 75% |
| `qwen3:8b` | fast | 71% | 93% | 93% | 25% |
| `qwen3:8b` | deep | 71% | 93% | 100% | 50% |

## Findings

- **Bigger models give better answers, and the measures that don't need a judge show it most
  clearly.** Key terms rise from 65% (3B) to 77% (7B) to 83% (qwen3:8b) in Fast mode. Cited
  expected files rise from 17–21% to 29–51%. No 3B answer used `path:start-end` citations; 12 of 60
  answers did for each larger model.
- **The judge is lenient**, so its scores sit close together. `llama3.1:8b` gave the 3B answers
  82%, where the 3B grading itself gave 62%. It ranks `qwen2.5-coder:7b` highest (87–88%).
- **The best balance on CPU is `qwen2.5-coder:7b`.** It is about as good as `qwen3:8b`, has the
  top judge score, and is 1.4–1.7 times faster. `qwen3:8b` mentions the most key terms but takes
  about three minutes per answer here.
- **Deep mode doesn't research with the larger models.** They answered straight from the starting
  search (1.0 steps on average, the search itself) and used no tools, so Deep mode was slower
  Fast mode with a different prompt. The 3B model did call tools (2.1 steps) but no better for it.
  The agent prompt needs work before Deep mode can pay off; a stronger API model may also behave
  differently.
- **Architecture questions are the weak spot for everyone** (25–75%), since they need the whole
  picture rather than a few excerpts.
- **Speed is limited by the hardware.** These times are for a CPU-only machine; a GPU or Apple
  Silicon runs the same 7–8B models several times faster.
