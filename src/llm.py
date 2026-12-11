"""Shared local Hugging Face LLM inference module for CPU execution."""

from __future__ import annotations

from dataclasses import dataclass
import os
import threading
import time
from typing import Any, Callable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
ENV_MODEL_ID = "LOCAL_LLM_MODEL_ID"


class LLMInferenceError(RuntimeError):
    """Raised when local LLM loading or generation fails."""


@dataclass(frozen=True)
class LLMResult:
    """Structured result from local LLM generation or explicit fallback."""

    text: str
    model_id: str
    latency_seconds: float
    used_fallback: bool
    fallback_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None

    @property
    def is_genuine_llm(self) -> bool:
        """Return True only when produced by actual model inference."""
        return not self.used_fallback


@dataclass
class LoadedLocalLLM:
    """Cached tokenizer and CPU model pair loaded once per process."""

    model_id: str
    tokenizer: Any
    model: Any
    load_seconds: float


_LOCK = threading.Lock()
_LOADED_CACHE: dict[str, LoadedLocalLLM] = {}


def get_configured_model_id(model_id: str | None = None) -> str:
    """Resolve the model identifier from argument, env var, or default."""
    if isinstance(model_id, str) and model_id.strip():
        return model_id.strip()
    env_value = os.environ.get(ENV_MODEL_ID, "").strip()
    return env_value or DEFAULT_MODEL_ID


def reset_llm_cache() -> None:
    """Clear the process-level model singleton cache (for isolated tests)."""
    with _LOCK:
        _LOADED_CACHE.clear()


def get_local_llm(
    model_id: str | None = None,
    *,
    local_files_only: bool = False,
) -> LoadedLocalLLM:
    """
    Load and cache the local tokenizer and causal LM once per process.

    Loads in evaluation mode on CPU with torch.float32. Raises
    LLMInferenceError if loading fails.
    """
    resolved_id = get_configured_model_id(model_id)

    with _LOCK:
        cached = _LOADED_CACHE.get(resolved_id)
        if cached is not None:
            return cached

        t0 = time.perf_counter()
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                resolved_id,
                local_files_only=local_files_only,
            )
            model = AutoModelForCausalLM.from_pretrained(
                resolved_id,
                dtype=torch.float32,
                local_files_only=local_files_only,
            )
            model.to("cpu")
            model.eval()
        except Exception as exc:
            raise LLMInferenceError(
                f"Failed to load local LLM '{resolved_id}': {exc}"
            ) from exc

        loaded = LoadedLocalLLM(
            model_id=resolved_id,
            tokenizer=tokenizer,
            model=model,
            load_seconds=time.perf_counter() - t0,
        )
        _LOADED_CACHE[resolved_id] = loaded
        return loaded


def _format_chat_prompt(
    tokenizer: Any,
    prompt: str,
    system_prompt: str | None,
) -> str:
    """Apply the tokenizer's chat template when available."""
    messages = []
    if isinstance(system_prompt, str) and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": prompt})

    if hasattr(tokenizer, "apply_chat_template") and getattr(
        tokenizer, "chat_template", None
    ):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    if system_prompt and system_prompt.strip():
        return f"{system_prompt.strip()}\n\n{prompt}"
    return prompt


def generate_text(
    prompt: str,
    *,
    system_prompt: str | None = None,
    model_id: str | None = None,
    max_new_tokens: int = 64,
    local_files_only: bool = False,
    allow_fallback: bool = False,
    use_fallback: bool = False,
    fallback_fn: Callable[[], str] | None = None,
) -> LLMResult:
    """
    Generate deterministic text from the local CPU LLM or explicit fallback.

    By default (`allow_fallback=False` and `use_fallback=False`), any model
    loading or generation error raises `LLMInferenceError` instead of falling
    back silently.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise LLMInferenceError("Prompt must be a non-empty string.")
    if max_new_tokens <= 0:
        raise LLMInferenceError("max_new_tokens must be a positive integer.")

    if use_fallback:
        if fallback_fn is None:
            raise LLMInferenceError(
                "Explicit fallback mode requested without a fallback_fn."
            )
        t0 = time.perf_counter()
        fallback_text = fallback_fn()
        return LLMResult(
            text=fallback_text,
            model_id="deterministic-fallback",
            latency_seconds=time.perf_counter() - t0,
            used_fallback=True,
            fallback_reason="explicit_use_fallback",
        )

    t0 = time.perf_counter()
    try:
        loaded = get_local_llm(
            model_id=model_id,
            local_files_only=local_files_only,
        )
        tokenizer = loaded.tokenizer
        model = loaded.model

        rendered_prompt = _format_chat_prompt(tokenizer, prompt, system_prompt)
        encoded = tokenizer(rendered_prompt, return_tensors="pt")
        inputs = {
            k: (v.to("cpu") if hasattr(v, "to") else v)
            for k, v in encoded.items()
        }
        input_len = int(inputs["input_ids"].shape[1])

        eos_id = getattr(tokenizer, "eos_token_id", None)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = eos_id

        gen_config = GenerationConfig(
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            max_new_tokens=max_new_tokens,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                generation_config=gen_config,
            )

        generated_ids = output_ids[0][input_len:]
        decoded = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        ).strip()
        elapsed = time.perf_counter() - t0
        return LLMResult(
            text=decoded,
            model_id=loaded.model_id,
            latency_seconds=elapsed,
            used_fallback=False,
            input_tokens=input_len,
            output_tokens=int(len(generated_ids)),
        )
    except Exception as exc:
        if allow_fallback and fallback_fn is not None:
            fallback_text = fallback_fn()
            return LLMResult(
                text=fallback_text,
                model_id="deterministic-fallback",
                latency_seconds=time.perf_counter() - t0,
                used_fallback=True,
                fallback_reason=str(exc),
            )
        if isinstance(exc, LLMInferenceError):
            raise
        raise LLMInferenceError(
            f"Local LLM generation failed: {exc}"
        ) from exc
