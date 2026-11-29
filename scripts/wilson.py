"""
scripts/wilson.py
─────────────────
Compute 95% Wilson confidence intervals and exact two-sided McNemar p-values
from the held-out test JSON results (Groq vs local Ollama models).

Usage:
    python -m scripts.wilson
"""

import json
import math
from pathlib import Path

EVAL = Path("eval")
RUNS = [
    ("test_groq_rerun", "groq", "openai/gpt-oss-120b"),
    ("test_ollama_llama32", "ollama", "llama3.2"),
    ("test_ollama_qwen25_3b", "ollama", "qwen2.5:3b"),
]


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """
    95% Wilson score interval for a binomial proportion k / n (z = 1.96).
    Suitable for small sample sizes (n = 11 or n = 8) where the normal approximation fails.
    """
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact(b: int, c: int) -> float:
    """
    Exact two-sided McNemar test p-value from discordant pairs (b vs c) under Binomial(b + c, 0.5).
    b = correct on reference only; c = correct on candidate only.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def load_run(tag: str) -> dict:
    """Read one evaluation JSON file from eval/."""
    path = EVAL / f"results_{tag}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(data: dict) -> dict:
    """Extract counts and latency metrics directly from a results_<tag>.json dictionary."""
    rows = data["rows"]
    ins = [r for r in rows if r["in_scope"]]
    outs = [r for r in rows if not r["in_scope"]]
    answered = [r for r in rows if not r["refused"] and r.get("grounding") and r["grounding"].get("checked")]

    n_in = len(ins)
    k_correct = sum(1 for r in ins if r.get("correct"))
    ci_in_lo, ci_in_hi = wilson_ci(k_correct, n_in)

    n_out = len(outs)
    k_refused = sum(1 for r in outs if r.get("refused"))
    k_ref_gate = sum(1 for r in outs if r.get("refused_by") == "gate")
    k_ref_llm = sum(1 for r in outs if r.get("refused_by") == "llm")
    ci_out_lo, ci_out_hi = wilson_ci(k_refused, n_out)

    k_invented = sum(1 for r in outs if not r.get("refused"))
    n_answered = len(answered)
    k_grounded = sum(1 for r in answered if r["grounding"].get("grounded"))

    m = data["metrics"]
    s = data["settings"]
    return {
        "backend": s.get("llm_backend", "groq"),
        "model": s.get("llm_answer_model", s["llm"]),
        "k_correct": k_correct,
        "n_in": n_in,
        "ci_in": (ci_in_lo, ci_in_hi),
        "k_refused": k_refused,
        "n_out": n_out,
        "k_ref_gate": k_ref_gate,
        "k_ref_llm": k_ref_llm,
        "ci_out": (ci_out_lo, ci_out_hi),
        "k_invented": k_invented,
        "k_grounded": k_grounded,
        "n_answered": n_answered,
        "latency_p50_s": m["latency_p50_s"],
        "latency_p95_s": m["latency_p95_s"],
        "llm_p50_s": m["llm_p50_s"],
        "in_scope_by_question": {r["question"]: bool(r.get("correct")) for r in ins},
    }


def main() -> None:
    loaded = {tag: summarize(load_run(tag)) for tag, _, _ in RUNS}

    print("=== Summary Table (French) ===\n")
    print("| Backend | Modèle | Correctes x/11 (IC Wilson 95 %) | Refus x/8 (filtre / LLM) | Inventées | Vérifiées par le juge | Latence p50 / p95 | dont LLM p50 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for tag, _, _ in RUNS:
        r = loaded[tag]
        ci_in_lo, ci_in_hi = r["ci_in"]
        ci_out_lo, ci_out_hi = r["ci_out"]
        pct_in = round(100 * r["k_correct"] / r["n_in"])
        pct_gr = round(100 * r["k_grounded"] / r["n_answered"]) if r["n_answered"] else 0
        print(
            f"| `{r['backend']}` | `{r['model']}` | "
            f"{r['k_correct']}/{r['n_in']} ({pct_in} %, IC {ci_in_lo*100:.0f}–{ci_in_hi*100:.0f} %) | "
            f"{r['k_refused']}/{r['n_out']} ({r['k_ref_gate']} filtre / {r['k_ref_llm']} LLM, IC {ci_out_lo*100:.0f}–{ci_out_hi*100:.0f} %) | "
            f"{r['k_invented']}/{r['n_out']} | "
            f"{r['k_grounded']}/{r['n_answered']} ({pct_gr} %) | "
            f"{r['latency_p50_s']:.2f} s / {r['latency_p95_s']:.2f} s | "
            f"{r['llm_p50_s']:.2f} s |"
        )

    print("\n=== Summary Table (English, for README.md) ===\n")
    print("| Backend | Generation model | Correct x/11 (95% Wilson CI) | Refusals x/8 (gate / LLM, 95% Wilson CI) | Invented | Grounded by judge | Latency p50 / p95 | of which LLM p50 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for tag, _, _ in RUNS:
        r = loaded[tag]
        ci_in_lo, ci_in_hi = r["ci_in"]
        ci_out_lo, ci_out_hi = r["ci_out"]
        pct_in = round(100 * r["k_correct"] / r["n_in"])
        pct_gr = round(100 * r["k_grounded"] / r["n_answered"]) if r["n_answered"] else 0
        print(
            f"| `{r['backend']}` | `{r['model']}` | "
            f"{r['k_correct']}/{r['n_in']} ({pct_in}%, CI {ci_in_lo*100:.0f}–{ci_in_hi*100:.0f}%) | "
            f"{r['k_refused']}/{r['n_out']} ({r['k_ref_gate']} gate / {r['k_ref_llm']} LLM, CI {ci_out_lo*100:.0f}–{ci_out_hi*100:.0f}%) | "
            f"{r['k_invented']}/{r['n_out']} | "
            f"{r['k_grounded']}/{r['n_answered']} ({pct_gr}%) | "
            f"{r['latency_p50_s']:.2f} s / {r['latency_p95_s']:.2f} s | "
            f"{r['llm_p50_s']:.2f} s |"
        )

    print("\n=== Paired Exact McNemar Test vs groq_rerun (11 in-scope questions) ===\n")
    ref = loaded["test_groq_rerun"]["in_scope_by_question"]
    for tag in ("test_ollama_llama32", "test_ollama_qwen25_3b"):
        cand = loaded[tag]["in_scope_by_question"]
        assert set(ref.keys()) == set(cand.keys()), "Question mismatch between runs"
        # b = correct on groq_rerun only; c = correct on local model only
        groq_only = [q for q in ref if ref[q] and not cand[q]]
        local_only = [q for q in ref if not ref[q] and cand[q]]
        both_ok = sum(1 for q in ref if ref[q] and cand[q])
        both_fail = sum(1 for q in ref if not ref[q] and not cand[q])
        b, c = len(groq_only), len(local_only)
        p_val = mcnemar_exact(b, c)
        print(f"Model: {loaded[tag]['model']} ({tag}) vs {loaded['test_groq_rerun']['model']} (test_groq_rerun)")
        print(f"  concordant : both correct = {both_ok}, both wrong/refused = {both_fail}")
        print(f"  discordant : groq_only (b) = {b}, local_only (c) = {c}")
        for q in groq_only:
            print(f"    - groq correct, local failed: {q!r}")
        for q in local_only:
            print(f"    - local correct, groq failed: {q!r}")
        print(f"  exact two-sided McNemar p-value = {p_val:.4f}\n")


if __name__ == "__main__":
    main()
