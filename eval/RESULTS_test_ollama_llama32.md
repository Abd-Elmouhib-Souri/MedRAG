# MedRAG evaluation results (test set)

Corpus: 4 fictional multi-page records, 11 answerable questions (FR/EN/AR, with typos) and 8 unanswerable ones — held-out questions, never used to tune the system.

Settings: backend `ollama`, LLM `llama3.2`, rewriting/judge `openai/gpt-oss-20b`, reranker `BAAI/bge-reranker-v2-m3`, threshold 0.0034, chunk size 600, drug-class expansion off.

Machine (local part: embeddings, BM25, reranker): 13th Gen Intel(R) Core(TM) i5-13450HX, 16 logical cores, 39.7 GB RAM, CPU only, Windows 11. LLM calls run on Groq's servers, so their time includes the network.

| Metric | Value |
| --- | --- |
| Retrieval hit@5 (right page among sources) | 91% |
| Answer accuracy (expected facts in the answer) | 64% |
| Refusal on unanswerable questions | 100% (gate 100%, LLM 0%) |
| False refusal on answerable questions | 27% |
| Grounded answers (judge found no unsupported sentence) | 75% |
| Latency p50 / p95, end to end | 4.58 s / 6.62 s |
| - of which search (hybrid retrieval + reranker), p50 / p95 | 1.55 s / 2.73 s |
| - of which LLM (rewrite + answer + judge), p50 / p95 | 3.03 s / 4.52 s |
