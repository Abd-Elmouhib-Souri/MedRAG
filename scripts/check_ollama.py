"""
scripts/check_ollama.py
───────────────────────
End-to-end smoke test of MedRAG with the local Ollama generation backend.

Indexes one fictional record from eval/corpus into a temporary ChromaDB folder
(never touching data/chroma_db or eval/chroma_db), runs a control question that
does not appear in eval/questions*.json, and prints:
  - the httpx log line ("POST http://localhost:11434/api/chat ... 200 OK"),
  - the generated answer,
  - the retrieved sources (page + reranker score),
  - refused and grounding check status,
  - eval_count and prompt_eval_count captured from that single ChatOllama call,
  - timings_ms.

Usage:
    $env:LLM_BACKEND="ollama"; $env:OLLAMA_MODEL="llama3.2"; python -m scripts.check_ollama
"""

import json
import logging
import shutil
import tempfile
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler

from app import config

# Point ChromaDB to an isolated temporary directory BEFORE importing the pipeline,
# so neither data/chroma_db (demo) nor eval/chroma_db (evaluation) is touched.
TMP_CHROMA_DIR = tempfile.mkdtemp(prefix="medrag_check_ollama_")
config.CHROMA_DIR = TMP_CHROMA_DIR
config.LLM_BACKEND = "ollama"

# Ensure httpx logs the exact HTTP request and status code ("POST .../api/chat ... 200 OK").
logging.getLogger("httpx").setLevel(logging.INFO)

import app.llm_chain as llm_chain
from app.document_loader import load_pdf, split_text_with_metadata
from app.rag_pipeline import query_medrag
from app.vector_store import create_vector_store

RECORD_PDF = Path("eval/corpus/dossier_ben_amor_hedi.pdf")
# Control question on dossier_ben_amor_hedi (page 1: 67 ans, Dr Sassi), not in eval/questions*.json.
CONTROL_QUESTION = "Qui est le médecin traitant de Hédi Ben Amor et quel est l'âge du patient ?"


class _OllamaMetricsHandler(BaseCallbackHandler):
    """Capture token counts from the single ChatOllama generation call via on_llm_end."""

    def __init__(self) -> None:
        self.meta: dict = {}

    def on_llm_end(self, response, **kwargs) -> None:
        for gen_list in response.generations:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                meta = getattr(msg, "response_metadata", None) or {}
                if "eval_count" in meta or "prompt_eval_count" in meta:
                    self.meta = meta


def main() -> None:
    if not RECORD_PDF.exists():
        from scripts import make_eval_corpus
        make_eval_corpus.main()

    handler = _OllamaMetricsHandler()
    real_get_llm = llm_chain.get_llm

    def _wrapped_get_llm(kind: str = "strong"):
        """Attach the token-count callback to the 'strong' model only, inside this script."""
        llm = real_get_llm(kind)
        if kind != "fast":
            return llm.with_config({"callbacks": [handler]})
        return llm

    # Wrap get_llm in app.llm_chain so get_llm_chain() attaches our callback on the single call.
    llm_chain.get_llm = _wrapped_get_llm

    try:
        chunks = split_text_with_metadata(load_pdf(str(RECORD_PDF)))
        create_vector_store(chunks, collection_name=RECORD_PDF.stem)

        print(f"Backend      : {config.LLM_BACKEND}")
        print(f"Model        : {config.active_answer_model()}")
        print(f"Temp Chroma  : {TMP_CHROMA_DIR}")
        print(f"Collection   : {RECORD_PDF.stem} ({len(chunks)} chunks)")
        print(f"Question     : {CONTROL_QUESTION}\n")

        result = query_medrag(CONTROL_QUESTION, collection_name=RECORD_PDF.stem)

        sources_summary = [{"page": s["page"], "score": s["score"]} for s in result["sources"]]
        print("\n--- END-TO-END RESULT ---")
        print(f"answer            : {result['answer']}")
        print(f"sources           : {json.dumps(sources_summary, ensure_ascii=False)}")
        print(f"refused           : {result['refused']}")
        print(f"grounding         : {json.dumps(result['grounding'], ensure_ascii=False)}")
        print(f"eval_count        : {handler.meta.get('eval_count')}")
        print(f"prompt_eval_count : {handler.meta.get('prompt_eval_count')}")
        print(f"timings_ms        : {json.dumps(result['timings_ms'], ensure_ascii=False)}")
    finally:
        llm_chain.get_llm = real_get_llm
        shutil.rmtree(TMP_CHROMA_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
