"""
tests/test_llm_backend.py
─────────────────────────
Offline unit tests for the LLM backend selector in app/llm_chain.py.

tests/conftest.py replaces app.llm_chain.get_llm with FAKE_LLM inside an autouse
fixture at test run time. Capturing REAL_GET_LLM at module import time (before any
fixture runs) lets us exercise the real factory without touching the other tests.
"""

import pytest
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

import app.llm_chain
from app import config
from tests.conftest import FAKE_LLM

# Capture the real factory at import time, before conftest's autouse fixture patches it.
REAL_GET_LLM = app.llm_chain.get_llm


def test_groq_backend_returns_chatgroq_for_strong(monkeypatch):
    """LLM_BACKEND=groq -> 'strong' builds a real ChatGroq instance (default behavior)."""
    monkeypatch.setattr(config, "LLM_BACKEND", "groq")
    monkeypatch.setattr(config, "MODEL_STRONG", "openai/gpt-oss-120b")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_dummy")

    llm = REAL_GET_LLM("strong")
    assert llm is not FAKE_LLM
    assert isinstance(llm, ChatGroq)
    assert llm.model_name == "openai/gpt-oss-120b"
    assert llm.temperature == pytest.approx(0.0, abs=1e-7)  # ChatGroq clamps 0.0 to 1e-8


def test_ollama_backend_returns_chatollama_for_strong_without_groq_key(monkeypatch):
    """LLM_BACKEND=ollama -> 'strong' builds a ChatOllama with model, base_url, num_ctx and timeout."""
    monkeypatch.setattr(config, "LLM_BACKEND", "ollama")
    monkeypatch.setattr(config, "OLLAMA_MODEL", "qwen2.5:3b")
    monkeypatch.setattr(config, "OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setattr(config, "OLLAMA_NUM_CTX", 4096)
    monkeypatch.setattr(config, "OLLAMA_TIMEOUT", 300)
    # In ollama mode, building the "strong" generation model must not require GROQ_API_KEY.
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    llm = REAL_GET_LLM("strong")
    assert llm is not FAKE_LLM
    assert isinstance(llm, ChatOllama)
    assert llm.model == "qwen2.5:3b"
    assert llm.base_url == "http://localhost:11434"
    assert llm.num_ctx == 4096
    assert llm.temperature == 0.0
    assert llm.client_kwargs == {"timeout": 300}


def test_ollama_backend_keeps_fast_on_chatgroq(monkeypatch):
    """LLM_BACKEND=ollama -> 'fast' (query rewrite + grounding judge) stays on ChatGroq."""
    monkeypatch.setattr(config, "LLM_BACKEND", "ollama")
    monkeypatch.setattr(config, "MODEL_FAST", "openai/gpt-oss-20b")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_dummy")

    llm = REAL_GET_LLM("fast")
    assert llm is not FAKE_LLM
    assert isinstance(llm, ChatGroq)
    assert llm.model_name == "openai/gpt-oss-20b"


def test_invalid_backend_raises_clear_error(monkeypatch):
    """An unknown LLM_BACKEND value raises ValueError instead of falling back silently."""
    monkeypatch.setattr(config, "LLM_BACKEND", "unknown_provider")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_dummy")

    with pytest.raises(ValueError, match="Unknown LLM_BACKEND"):
        REAL_GET_LLM("strong")
    with pytest.raises(ValueError, match="Unknown LLM_BACKEND"):
        REAL_GET_LLM("fast")


def test_root_endpoint_exposes_active_backend_and_model(client, monkeypatch):
    """GET / reports llm_backend and llm_answer_model for the selected backend."""
    monkeypatch.setattr(config, "LLM_BACKEND", "ollama")
    monkeypatch.setattr(config, "OLLAMA_MODEL", "llama3.2")
    settings = client.get("/").json()["settings"]
    assert settings["llm_backend"] == "ollama"
    assert settings["llm_answer_model"] == "llama3.2"


def test_write_markdown_handles_legacy_result_without_new_keys(tmp_path, monkeypatch):
    """Older results_*.json lack llm_backend and llm_answer_model; write_markdown must still work."""
    from scripts import evaluate

    # Redirect EVAL to tmp_path so no file is ever written inside the tracked eval/ directory.
    monkeypatch.setattr(evaluate, "EVAL", tmp_path)
    legacy_result = {
        "settings": {
            "llm": "openai/gpt-oss-120b",
            "llm_fast": "openai/gpt-oss-20b",
            "reranker": "BAAI/bge-reranker-v2-m3",
            "threshold": 0.0034,
            "chunk_size": 600,
            "drug_class_expansion": False,
            "machine": {"cpu": "Test CPU", "logical_cores": 8, "ram_gb": 16.0,
                        "device": "CPU only", "os": "Windows 11"},
        },
        "metrics": {
            "in_scope": 11, "out_of_scope": 8,
            "retrieval_hit_at_5": 0.909, "answer_accuracy": 0.909,
            "out_of_scope_refusal_rate": 1.0, "out_of_scope_refused_by_gate": 1.0,
            "out_of_scope_refused_by_llm": 0.0, "false_refusal_rate": 0.0,
            "grounded_answer_rate": 1.0,
            "latency_p50_s": 2.4, "latency_p95_s": 3.5,
            "retrieval_p50_s": 1.5, "retrieval_p95_s": 1.8,
            "llm_p50_s": 0.9, "llm_p95_s": 1.5,
        },
    }
    evaluate.write_markdown(legacy_result, split="test", tag="legacy")
    md_text = (tmp_path / "RESULTS_legacy.md").read_text(encoding="utf-8")
    assert "backend `groq`, LLM `openai/gpt-oss-120b`" in md_text


def test_machine_info_returns_none_when_nvidia_smi_fails(monkeypatch):
    """If nvidia-smi is absent or fails, machine_info()['gpu'] is None without raising."""
    from scripts import evaluate

    def _missing_nvidia_smi(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi not found")

    monkeypatch.setattr(evaluate.subprocess, "check_output", _missing_nvidia_smi)
    info = evaluate.machine_info()
    assert info["gpu"] is None


def test_ollama_placement_returns_none_when_api_ps_is_unreachable(monkeypatch):
    """If GET /api/ps is unreachable, _ollama_placement() returns None without raising."""
    import requests
    from scripts import evaluate

    def _unreachable(*args, **kwargs):
        raise requests.ConnectionError("connection refused")

    monkeypatch.setattr(requests, "get", _unreachable)
    assert evaluate._ollama_placement() is None


