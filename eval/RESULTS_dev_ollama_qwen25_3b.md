# MedRAG evaluation results (dev set)

Corpus: 4 fictional multi-page records, 20 answerable questions (FR/EN/AR, with typos) and 12 unanswerable ones — the dev questions used for tuning (expect optimistic numbers).

Settings: backend `ollama`, LLM `qwen2.5:3b`, rewriting/judge `openai/gpt-oss-20b`, reranker `BAAI/bge-reranker-v2-m3`, threshold 0.0034, chunk size 600, drug-class expansion off.

Machine (local part: embeddings, BM25, reranker): 13th Gen Intel(R) Core(TM) i5-13450HX, 16 logical cores, 39.7 GB RAM, CPU only, Windows 11. LLM calls run on Groq's servers, so their time includes the network.

| Metric | Value |
| --- | --- |
| Retrieval hit@5 (right page among sources) | 95% |
| Answer accuracy (expected facts in the answer) | 65% |
| Refusal on unanswerable questions | 100% (gate 100%, LLM 0%) |
| False refusal on answerable questions | 30% |
| Grounded answers (judge found no unsupported sentence) | 100% |
| Latency p50 / p95, end to end | 4.37 s / 6.24 s |
| - of which search (hybrid retrieval + reranker), p50 / p95 | 1.25 s / 2.56 s |
| - of which LLM (rewrite + answer + judge), p50 / p95 | 3.18 s / 4.42 s |
