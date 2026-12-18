"""Unit tests for the isolated Ollama client and Phase D2 benchmark wiring."""

from __future__ import annotations

import json
import httpx
import pytest

import src.ollama_client as ollama_module
from src.guarded_rag import answer_with_guarded_rag
from src.llm import LLMInferenceError, LLMResult
from src.rag_verifier import CANONICAL_REFUSAL
from tests.test_partD_guarded_rag import CORPUS_IDS, DOCS, _make_context


def test_ollama_env_configuration_and_defaults(monkeypatch):
    monkeypatch.delenv(ollama_module.ENV_OLLAMA_MODEL, raising=False)
    monkeypatch.delenv(ollama_module.ENV_OLLAMA_BASE_URL, raising=False)
    assert ollama_module.get_configured_ollama_model() == "qwen2.5:1.5b-instruct"
    assert ollama_module.get_configured_ollama_base_url() == "http://127.0.0.1:11434"

    monkeypatch.setenv(ollama_module.ENV_OLLAMA_MODEL, "custom-qwen:test")
    monkeypatch.setenv(ollama_module.ENV_OLLAMA_BASE_URL, "http://127.0.0.1:11435/")
    assert ollama_module.get_configured_ollama_model() == "custom-qwen:test"
    assert ollama_module.get_configured_ollama_base_url() == "http://127.0.0.1:11435"


def test_check_ollama_health_fails_without_fallback_when_unavailable(monkeypatch):
    class UnavailableClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url):
            raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(ollama_module.httpx, "Client", UnavailableClient)
    with pytest.raises(LLMInferenceError, match="unavailable"):
        ollama_module.check_ollama_health()


def test_check_ollama_health_fails_when_requested_model_missing(monkeypatch):
    class WrongModelClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url):
            req = httpx.Request("GET", url)
            if url.endswith("/api/version"):
                return httpx.Response(200, request=req, json={"version": "0.40.23"})
            return httpx.Response(
                200,
                request=req,
                json={"models": [{"name": "other-model:latest"}]},
            )

    monkeypatch.setattr(ollama_module.httpx, "Client", WrongModelClient)
    with pytest.raises(LLMInferenceError, match="not installed"):
        ollama_module.check_ollama_health(model_id="qwen2.5:1.5b-instruct")


def test_generate_with_ollama_enforces_deterministic_options_and_parses_tokens(monkeypatch):
    captured: dict = {}

    class SuccessClient:
        def __init__(self, *args, **kwargs):
            captured["timeout"] = kwargs.get("timeout")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None):
            captured["url"] = url
            captured["json"] = json
            req = httpx.Request("POST", url)
            return httpx.Response(
                200,
                request=req,
                json={
                    "model": "qwen2.5:1.5b-instruct",
                    "response": '{"answer": "ok", "citations": ["ZPOL-DL-01"], "abstained": false, "abstention_reason": null}',
                    "prompt_eval_count": 321,
                    "eval_count": 28,
                },
            )

    monkeypatch.setattr(ollama_module.httpx, "Client", SuccessClient)
    res = ollama_module.generate_with_ollama(
        "Test prompt",
        model_id="qwen2.5:1.5b-instruct",
        max_new_tokens=160,
        timeout_seconds=45.0,
    )
    assert captured["url"] == "http://127.0.0.1:11434/api/generate"
    assert captured["timeout"] == 45.0
    assert captured["json"]["stream"] is False
    assert captured["json"]["options"] == {"temperature": 0.0, "seed": 42, "num_predict": 160}
    assert res.used_fallback is False
    assert res.is_genuine_llm is True
    assert res.model_id == "qwen2.5:1.5b-instruct"
    assert res.input_tokens == 321
    assert res.output_tokens == 28


def test_generate_with_ollama_handles_timeout_and_invalid_json(monkeypatch):
    class TimeoutClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None):
            raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(ollama_module.httpx, "Client", TimeoutClient)
    with pytest.raises(LLMInferenceError, match="timed out"):
        ollama_module.generate_with_ollama("Prompt")

    class MalformedResponseClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None):
            req = httpx.Request("POST", url)
            return httpx.Response(200, request=req, json={"model": "qwen2.5:1.5b-instruct"})

    monkeypatch.setattr(ollama_module.httpx, "Client", MalformedResponseClient)
    with pytest.raises(LLMInferenceError, match="missing string 'response'"):
        ollama_module.generate_with_ollama("Prompt")


def test_guarded_rag_with_custom_ollama_fn_preserves_q11_and_blocks_fallback():
    q = "I am allergic to peanuts, can the kitchen be told?"
    ctx = _make_context(q, ["ZPOL-QL-02"])

    def q11_gen(prompt: str, **kwargs) -> LLMResult:
        return LLMResult(
            text=json.dumps(
                {
                    "answer": (
                        "Yes, customers with a declared allergy can flag it at checkout; "
                        "the restaurant is notified but cross-contact cannot be guaranteed."
                    ),
                    "citations": ["ZPOL-QL-02"],
                    "abstained": False,
                    "abstention_reason": None,
                }
            ),
            model_id="qwen2.5:1.5b-instruct",
            latency_seconds=0.42,
            used_fallback=False,
        )

    res = answer_with_guarded_rag(
        q, ctx, corpus_doc_ids=CORPUS_IDS, generate_fn=q11_gen
    )
    assert res.verification.passed is True
    assert res.final_abstained is False
    assert res.final_citations == ["ZPOL-QL-02"]

    def bad_fallback_gen(prompt: str, **kwargs) -> LLMResult:
        return LLMResult(
            text="{}",
            model_id="fallback",
            latency_seconds=0.0,
            used_fallback=True,
        )

    with pytest.raises(LLMInferenceError, match="fallback"):
        answer_with_guarded_rag(
            q, ctx, corpus_doc_ids=CORPUS_IDS, generate_fn=bad_fallback_gen
        )


def test_guarded_rag_with_failing_ollama_abstains_safely():
    q = "Can I get a birthday discount?"
    ctx = _make_context(q, ["ZPOL-PY-02"])

    def broken_gen(prompt: str, **kwargs) -> LLMResult:
        raise LLMInferenceError("Ollama unavailable")

    res = answer_with_guarded_rag(
        q, ctx, corpus_doc_ids=set(DOCS.keys()), generate_fn=broken_gen
    )
    assert res.verification.passed is False
    assert res.final_abstained is True
    assert res.final_answer == CANONICAL_REFUSAL
    assert "Ollama unavailable" in (res.generation_error or "")
