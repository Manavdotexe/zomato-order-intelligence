from pathlib import Path

import pytest
import torch

import app.triage as triage_module
from app.triage import (
    ALLOWED_LABELS,
    classify_ticket,
    classify_ticket_with_metadata,
    format_triage_prompt,
    parse_triage_response,
)
import src.llm as llm_module
from src.llm import (
    DEFAULT_MODEL_ID,
    LLMInferenceError,
    LLMResult,
    generate_text,
    get_configured_model_id,
    get_local_llm,
    reset_llm_cache,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeEncoded(dict):
    pass


class _FakeTokenizer:
    def __init__(self, response_text: str):
        self.response_text = response_text
        self.chat_template = "dummy-template"
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.seen_prompts: list[str] = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return f"<|user|>\n{messages[-1]['content']}\n<|assistant|>"

    def __call__(self, text: str, return_tensors: str = "pt"):
        self.seen_prompts.append(text)
        return _FakeEncoded({"input_ids": torch.tensor([[10, 11, 12]])})

    def decode(self, token_ids, skip_special_tokens=True):
        return self.response_text


class _FakeModel:
    def __init__(self, fail_generate: bool = False):
        self.fail_generate = fail_generate
        self.devices: list[str] = []
        self.eval_called = False
        self.generate_calls: list[dict] = []

    def to(self, device: str):
        self.devices.append(device)
        return self

    def eval(self):
        self.eval_called = True
        return self

    def generate(self, **kwargs):
        self.generate_calls.append(kwargs)
        if self.fail_generate:
            raise RuntimeError("synthetic generation crash")
        input_ids = kwargs["input_ids"]
        extra = torch.tensor([[99, 100]])
        return torch.cat([input_ids, extra], dim=1)


@pytest.fixture(autouse=True)
def _clean_singleton_cache():
    reset_llm_cache()
    yield
    reset_llm_cache()


def test_configured_model_id_uses_env_and_default(monkeypatch):
    monkeypatch.delenv("LOCAL_LLM_MODEL_ID", raising=False)
    assert get_configured_model_id() == DEFAULT_MODEL_ID

    monkeypatch.setenv("LOCAL_LLM_MODEL_ID", "custom/model-id")
    assert get_configured_model_id() == "custom/model-id"
    assert get_configured_model_id("explicit/model") == "explicit/model"


def test_singleton_loads_tokenizer_and_model_once(monkeypatch):
    load_counts = {"tokenizer": 0, "model": 0}
    fake_tok = _FakeTokenizer('{"category": "refund"}')
    fake_model = _FakeModel()

    def fake_tok_from_pretrained(model_id, local_files_only=False):
        load_counts["tokenizer"] += 1
        return fake_tok

    def fake_model_from_pretrained(model_id, dtype=None, local_files_only=False):
        assert dtype == torch.float32
        load_counts["model"] += 1
        return fake_model

    monkeypatch.setattr(llm_module.AutoTokenizer, "from_pretrained", fake_tok_from_pretrained)
    monkeypatch.setattr(llm_module.AutoModelForCausalLM, "from_pretrained", fake_model_from_pretrained)

    first = get_local_llm()
    second = get_local_llm()

    assert first is second
    assert first.model is second.model
    assert first.tokenizer is second.tokenizer
    assert load_counts == {"tokenizer": 1, "model": 1}
    assert fake_model.devices == ["cpu"]
    assert fake_model.eval_called is True


def test_singleton_reuses_instance_across_local_files_only_flags(monkeypatch):
    load_counts = {"tokenizer": 0, "model": 0}
    fake_tok = _FakeTokenizer('{"category": "refund"}')
    fake_model = _FakeModel()

    def fake_tok_from_pretrained(model_id, local_files_only=False):
        load_counts["tokenizer"] += 1
        return fake_tok

    def fake_model_from_pretrained(model_id, dtype=None, local_files_only=False):
        load_counts["model"] += 1
        return fake_model

    monkeypatch.setattr(llm_module.AutoTokenizer, "from_pretrained", fake_tok_from_pretrained)
    monkeypatch.setattr(llm_module.AutoModelForCausalLM, "from_pretrained", fake_model_from_pretrained)

    assert get_local_llm(local_files_only=True) is get_local_llm(local_files_only=False)
    assert load_counts == {"tokenizer": 1, "model": 1}

    reset_llm_cache()
    assert get_local_llm(local_files_only=False) is get_local_llm(local_files_only=True)
    assert load_counts == {"tokenizer": 2, "model": 2}


def test_model_load_failure_raises_without_silent_fallback(monkeypatch):
    def broken_load(*args, **kwargs):
        raise OSError("missing model files")

    monkeypatch.setattr(llm_module.AutoTokenizer, "from_pretrained", broken_load)
    prompt = (REPO_ROOT / "prompts" / "triage_zero_shot.txt").read_text(encoding="utf-8")

    with pytest.raises(LLMInferenceError, match="Failed to load local LLM"):
        classify_ticket("Need my refund for cancelled order", prompt)


def test_generation_failure_raises_by_default_and_never_uses_regex(monkeypatch):
    fake_tok = _FakeTokenizer('{"category": "refund"}')
    fake_model = _FakeModel(fail_generate=True)

    monkeypatch.setattr(llm_module.AutoTokenizer, "from_pretrained", lambda *a, **k: fake_tok)
    monkeypatch.setattr(llm_module.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: fake_model)

    def forbidden_fallback(_text: str) -> str:
        raise AssertionError("_fallback_generate must not run silently by default")

    monkeypatch.setattr(triage_module, "_fallback_generate", forbidden_fallback)
    prompt = (REPO_ROOT / "prompts" / "triage_zero_shot.txt").read_text(encoding="utf-8")

    with pytest.raises(LLMInferenceError, match="Local LLM generation failed"):
        classify_ticket("Need my refund for cancelled order", prompt)


def test_explicit_fallback_modes_are_clearly_labelled(monkeypatch):
    prompt = (REPO_ROOT / "prompts" / "triage_zero_shot.txt").read_text(encoding="utf-8")

    # 1. Explicit use_fallback=True never calls the model and tags metadata.
    explicit = classify_ticket_with_metadata(
        "Need a refund for my cancelled order",
        prompt,
        use_fallback=True,
    )
    assert explicit.category == "refund"
    assert explicit.used_fallback is True
    assert explicit.is_genuine_llm is False
    assert explicit.model_id == "deterministic-fallback"
    assert explicit.fallback_reason == "explicit_use_fallback"

    # 2. Explicit allow_fallback=True after generation error tags metadata.
    fake_tok = _FakeTokenizer('{"category": "refund"}')
    fake_model = _FakeModel(fail_generate=True)
    monkeypatch.setattr(llm_module.AutoTokenizer, "from_pretrained", lambda *a, **k: fake_tok)
    monkeypatch.setattr(llm_module.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: fake_model)

    recovered = classify_ticket_with_metadata(
        "Payment failed twice on UPI",
        prompt,
        allow_fallback=True,
    )
    assert recovered.category == "payment_failure"
    assert recovered.used_fallback is True
    assert recovered.is_genuine_llm is False
    assert recovered.model_id == "deterministic-fallback"
    assert "synthetic generation crash" in (recovered.fallback_reason or "")


@pytest.mark.parametrize(
    ("raw_output", "expected_label", "expected_status"),
    [
        ('{"category": "refund"}', "refund", "valid_pure_json"),
        ('```json\n{\n  "category": "wrong_item"\n}\n```', "wrong_item", "valid_fenced_json"),
        ('```\n{"category": "account"}\n```', "account", "valid_fenced_json"),
        ('```json {"category": "refund"}```', "refund", "valid_fenced_json"),
        ('```json\n{"category": "delivery_delay"}```', "delivery_delay", "valid_fenced_json"),
        ('```python\n{"category": "refund"}\n```', None, "invalid_json"),
        ('```json\n{"category": "refund"}\n```\nNote:\n```', None, "invalid_json"),
        ('{"category": "refund"', None, "invalid_json"),
        ("I would classify this ticket as refund.", None, "invalid_json"),
        ('Answer:\n```json\n{"category": "refund"}\n```', None, "invalid_json"),
        ('{"category": "refund", "confidence": 0.95}', None, "invalid_schema"),
        ('["refund"]', None, "invalid_schema"),
        ('{"label": "refund"}', None, "invalid_schema"),
        ('{"category": "nonexistent_bucket"}', None, "invalid_label"),
        ("", None, "empty_output"),
    ],
)
def test_parse_triage_response_strict_schema_and_fences(
    raw_output, expected_label, expected_status
):
    label, status = parse_triage_response(raw_output)
    assert label == expected_label
    assert status == expected_status


def test_zero_shot_and_few_shot_prompts_dispatched_differently(monkeypatch):
    zero_template = (REPO_ROOT / "prompts" / "triage_zero_shot.txt").read_text(encoding="utf-8")
    few_template = (REPO_ROOT / "prompts" / "triage_few_shot.txt").read_text(encoding="utf-8")

    dispatched: list[tuple[str, int, bool]] = []

    def fake_generate(prompt, **kwargs):
        dispatched.append((prompt, kwargs.get("max_new_tokens"), kwargs.get("allow_fallback")))
        return LLMResult(
            text='{"category": "delivery_delay"}',
            model_id="mock-llm",
            latency_seconds=0.01,
            used_fallback=False,
        )

    monkeypatch.setattr(triage_module, "generate_text", fake_generate)

    ticket = "My order is late and has {braces} in text"
    zero_res = classify_ticket_with_metadata(ticket, zero_template)
    few_res = classify_ticket_with_metadata(ticket, few_template)

    assert len(dispatched) == 2
    assert dispatched[0][0] == format_triage_prompt(ticket, zero_template)
    assert dispatched[1][0] == format_triage_prompt(ticket, few_template)
    assert dispatched[0][0] != dispatched[1][0]
    assert "Examples:" not in dispatched[0][0]
    assert "Examples:" in dispatched[1][0]
    assert ticket in dispatched[0][0]
    assert ticket in dispatched[1][0]
    assert dispatched[0][2] is False and dispatched[1][2] is False
    assert zero_res.is_genuine_llm is True
    assert few_res.is_genuine_llm is True
    assert zero_res.category == "delivery_delay"
    assert few_res.category == "delivery_delay"


def test_generate_text_enforces_deterministic_cpu_greedy_config(monkeypatch):
    fake_tok = _FakeTokenizer('{"category": "food_quality"}')
    fake_model = _FakeModel()

    monkeypatch.setattr(llm_module.AutoTokenizer, "from_pretrained", lambda *a, **k: fake_tok)
    monkeypatch.setattr(llm_module.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: fake_model)

    result = generate_text("Classify ticket: food tasted stale", max_new_tokens=32)

    assert result.used_fallback is False
    assert result.is_genuine_llm is True
    assert result.text == '{"category": "food_quality"}'
    assert len(fake_model.generate_calls) == 1
    gen_cfg = fake_model.generate_calls[0]["generation_config"]
    assert gen_cfg.do_sample is False
    assert gen_cfg.temperature is None
    assert gen_cfg.top_p is None
    assert gen_cfg.top_k is None
    assert gen_cfg.max_new_tokens == 32


def test_real_cached_qwen_smoke_inference_zero_and_few_shot():
    zero_template = (REPO_ROOT / "prompts" / "triage_zero_shot.txt").read_text(encoding="utf-8")
    few_template = (REPO_ROOT / "prompts" / "triage_few_shot.txt").read_text(encoding="utf-8")

    # Confirm real singleton identity using locally cached weights.
    loaded_a = get_local_llm(local_files_only=True)
    loaded_b = get_local_llm(local_files_only=True)
    assert loaded_a is loaded_b
    assert loaded_a is get_local_llm(local_files_only=False)
    assert loaded_a.model_id == DEFAULT_MODEL_ID

    ticket = "need reimbursement for the cancelled order"
    zero_res = classify_ticket_with_metadata(ticket, zero_template, local_files_only=True)
    few_res = classify_ticket_with_metadata(ticket, few_template, local_files_only=True)

    assert zero_res.used_fallback is False and zero_res.is_genuine_llm is True
    assert few_res.used_fallback is False and few_res.is_genuine_llm is True
    assert zero_res.model_id == DEFAULT_MODEL_ID
    assert few_res.model_id == DEFAULT_MODEL_ID
    assert zero_res.formatted_prompt != few_res.formatted_prompt
    assert zero_res.category in ALLOWED_LABELS
    assert few_res.category in ALLOWED_LABELS
