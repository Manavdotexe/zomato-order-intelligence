"""Isolated local Ollama HTTP client for experimental Part D benchmarking."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from src.llm import LLMInferenceError, LLMResult

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5:1.5b-instruct"
ENV_OLLAMA_BASE_URL = "OLLAMA_BASE_URL"
ENV_OLLAMA_MODEL = "OLLAMA_MODEL"


def get_configured_ollama_base_url(base_url: str | None = None) -> str:
    """Resolve the Ollama base URL from argument, env var, or default."""
    if isinstance(base_url, str) and base_url.strip():
        return base_url.strip().rstrip("/")
    env_val = os.environ.get(ENV_OLLAMA_BASE_URL, "").strip()
    return (env_val or DEFAULT_OLLAMA_BASE_URL).rstrip("/")


def get_configured_ollama_model(model_id: str | None = None) -> str:
    """Resolve the Ollama model tag from argument, env var, or default."""
    if isinstance(model_id, str) and model_id.strip():
        return model_id.strip()
    env_val = os.environ.get(ENV_OLLAMA_MODEL, "").strip()
    return env_val or DEFAULT_OLLAMA_MODEL


def check_ollama_health(
    *,
    base_url: str | None = None,
    model_id: str | None = None,
    timeout_seconds: float = 5.0,
) -> dict[str, Any]:
    """
    Verify Ollama server reachability and exact target model availability.

    Raises LLMInferenceError without falling back to any other model or backend.
    """
    resolved_url = get_configured_ollama_base_url(base_url)
    resolved_model = get_configured_ollama_model(model_id)

    try:
        with httpx.Client(timeout=timeout_seconds) as client:
            ver_resp = client.get(f"{resolved_url}/api/version")
            ver_resp.raise_for_status()
            version_info = ver_resp.json()

            tags_resp = client.get(f"{resolved_url}/api/tags")
            tags_resp.raise_for_status()
            tags_payload = tags_resp.json()
    except httpx.TimeoutException as exc:
        raise LLMInferenceError(
            f"Ollama health check timed out at {resolved_url}: {exc}"
        ) from exc
    except httpx.RequestError as exc:
        raise LLMInferenceError(
            f"Ollama server unavailable at {resolved_url}: {exc}"
        ) from exc
    except (httpx.HTTPStatusError, ValueError, TypeError) as exc:
        raise LLMInferenceError(
            f"Invalid Ollama health response from {resolved_url}: {exc}"
        ) from exc

    models = tags_payload.get("models") if isinstance(tags_payload, dict) else None
    if not isinstance(models, list):
        raise LLMInferenceError(
            f"Malformed /api/tags payload from {resolved_url}: missing models list."
        )

    available_names = [
        str(entry.get("name", ""))
        for entry in models
        if isinstance(entry, dict) and entry.get("name")
    ]
    if resolved_model not in available_names:
        raise LLMInferenceError(
            f"Configured Ollama model '{resolved_model}' is not installed on {resolved_url}. "
            f"Available models: {available_names}"
        )

    return {
        "base_url": resolved_url,
        "model_id": resolved_model,
        "version": version_info.get("version") if isinstance(version_info, dict) else None,
        "available_models": available_names,
    }


def query_ollama_ps(
    *,
    base_url: str | None = None,
    timeout_seconds: float = 5.0,
) -> list[dict[str, Any]]:
    """Query Ollama `/api/ps` for currently loaded model memory/VRAM stats."""
    resolved_url = get_configured_ollama_base_url(base_url)
    with httpx.Client(timeout=timeout_seconds) as client:
        resp = client.get(f"{resolved_url}/api/ps")
        resp.raise_for_status()
        payload = resp.json()
    models = payload.get("models") if isinstance(payload, dict) else None
    return models if isinstance(models, list) else []


def generate_with_ollama(
    prompt: str,
    *,
    model_id: str | None = None,
    base_url: str | None = None,
    max_new_tokens: int = 160,
    timeout_seconds: float = 120.0,
    seed: int = 42,
    temperature: float = 0.0,
    system_prompt: str | None = None,
    keep_alive: str | int = "10m",
) -> LLMResult:
    """
    Run deterministic local inference against Ollama `/api/generate`.

    Never falls back to another model or heuristic output on errors.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise LLMInferenceError("Prompt must be a non-empty string.")

    resolved_url = get_configured_ollama_base_url(base_url)
    resolved_model = get_configured_ollama_model(model_id)

    request_body: dict[str, Any] = {
        "model": resolved_model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {
            "temperature": float(temperature),
            "seed": int(seed),
            "num_predict": int(max_new_tokens),
        },
    }
    if isinstance(system_prompt, str) and system_prompt.strip():
        request_body["system"] = system_prompt.strip()

    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=timeout_seconds) as client:
            resp = client.post(f"{resolved_url}/api/generate", json=request_body)
            resp.raise_for_status()
            payload = resp.json()
    except httpx.TimeoutException as exc:
        raise LLMInferenceError(
            f"Ollama generation timed out after {timeout_seconds}s for model '{resolved_model}': {exc}"
        ) from exc
    except httpx.RequestError as exc:
        raise LLMInferenceError(
            f"Ollama request failed for model '{resolved_model}' at {resolved_url}: {exc}"
        ) from exc
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text[:300] if exc.response is not None else str(exc)
        raise LLMInferenceError(
            f"Ollama HTTP {exc.response.status_code if exc.response is not None else 'error'} "
            f"for model '{resolved_model}': {detail}"
        ) from exc
    except (ValueError, TypeError) as exc:
        raise LLMInferenceError(
            f"Ollama returned non-JSON response for model '{resolved_model}': {exc}"
        ) from exc

    elapsed = time.perf_counter() - t0

    if not isinstance(payload, dict):
        raise LLMInferenceError("Ollama /api/generate payload must be a JSON object.")
    if payload.get("error"):
        raise LLMInferenceError(f"Ollama returned error: {payload['error']}")

    raw_response = payload.get("response")
    if not isinstance(raw_response, str):
        raise LLMInferenceError(
            "Ollama /api/generate payload missing string 'response' field."
        )

    prompt_tokens = payload.get("prompt_eval_count")
    output_tokens = payload.get("eval_count")

    return LLMResult(
        text=raw_response.strip(),
        model_id=str(payload.get("model") or resolved_model),
        latency_seconds=elapsed,
        used_fallback=False,
        fallback_reason=None,
        input_tokens=int(prompt_tokens) if isinstance(prompt_tokens, int) else None,
        output_tokens=int(output_tokens) if isinstance(output_tokens, int) else None,
    )
