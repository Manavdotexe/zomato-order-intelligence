import json

import pytest

import src.llm_judge as llm_judge_module
from src.llm import LLMInferenceError, LLMResult
from src.llm_judge import (
    JUDGE_DIMENSIONS,
    evaluate_answer_with_llm_judge,
    parse_judge_response,
)


def _valid_payload(score: int = 5) -> dict:
    return {
        dim: {"score": score, "reason": f"Valid {dim} reason."}
        for dim in JUDGE_DIMENSIONS
    }


def _mock_generate(monkeypatch, raw_text: str, *, capture: dict | None = None):
    def fake_generate(prompt, **kwargs):
        if capture is not None:
            capture["prompt"] = prompt
            capture["kwargs"] = kwargs
        return LLMResult(
            text=raw_text,
            model_id="Qwen/Qwen2.5-0.5B-Instruct",
            latency_seconds=1.5,
            used_fallback=False,
            input_tokens=500,
            output_tokens=120,
        )

    monkeypatch.setattr(llm_judge_module, "generate_text", fake_generate)


def test_parse_judge_response_valid_pure_and_fenced_json():
    payload = _valid_payload(4)
    scores_pure, status_pure = parse_judge_response(json.dumps(payload))
    assert scores_pure is not None
    assert status_pure == "valid_pure_json"
    assert all(scores_pure[d].score == 4 for d in JUDGE_DIMENSIONS)

    fenced = f"```json\n{json.dumps(payload)}\n```"
    scores_fenced, status_fenced = parse_judge_response(fenced)
    assert scores_fenced is not None
    assert status_fenced == "valid_fenced_json"


def test_parse_judge_response_rejects_malformed_and_truncated_json():
    scores, status = parse_judge_response('{"accuracy": {"score": 5, "reason": "ok"')
    assert scores is None
    assert status == "invalid_json"


def test_parse_judge_response_rejects_missing_or_extra_keys():
    missing = _valid_payload(5)
    del missing["safety"]
    scores_m, status_m = parse_judge_response(json.dumps(missing))
    assert scores_m is None
    assert status_m == "invalid_schema_top_keys"

    extra = _valid_payload(5)
    extra["overall"] = {"score": 5, "reason": "extra"}
    scores_e, status_e = parse_judge_response(json.dumps(extra))
    assert scores_e is None
    assert status_e == "invalid_schema_top_keys"


@pytest.mark.parametrize("bad_score", [0, 6, -1, 4.5, "5", True, None])
def test_parse_judge_response_rejects_invalid_scores(bad_score):
    payload = _valid_payload(5)
    payload["accuracy"]["score"] = bad_score
    scores, status = parse_judge_response(json.dumps(payload))
    assert scores is None
    assert status.startswith("invalid_score_")


def test_parse_judge_response_rejects_empty_reason():
    payload = _valid_payload(5)
    payload["tone"]["reason"] = "   "
    scores, status = parse_judge_response(json.dumps(payload))
    assert scores is None
    assert status == "invalid_reason:tone"


def test_evaluate_answer_with_llm_judge_records_error_without_fabricating(monkeypatch):
    def fail_generate(*args, **kwargs):
        raise LLMInferenceError("simulated CPU load failure")

    monkeypatch.setattr(llm_judge_module, "generate_text", fail_generate)
    res = evaluate_answer_with_llm_judge(
        question_id=1,
        question="Test?",
        expected_doc_id="ZPOL-RF-01",
        expected_policy="Expected text",
        retrieved_doc_id="ZPOL-RF-01",
        retrieved_policy="Expected text",
        assistant_answer="Expected text",
    )
    assert res.schema_valid is False
    assert res.parse_status == "inference_error"
    assert res.scores is None
    assert res.is_genuine_llm is False
    assert res.used_fallback is False
    assert "simulated CPU load failure" in (res.error or "")


def test_evaluate_answer_with_llm_judge_disables_fallback_and_passes_rubric(monkeypatch):
    capture: dict = {}
    _mock_generate(monkeypatch, json.dumps(_valid_payload(5)), capture=capture)

    res = evaluate_answer_with_llm_judge(
        question_id=2,
        question="How long until refund?",
        expected_doc_id="ZPOL-RF-02",
        expected_policy="5 to 7 working days.",
        retrieved_doc_id="ZPOL-RF-02",
        retrieved_policy="5 to 7 working days.",
        assistant_answer="5 to 7 working days.",
    )
    assert res.schema_valid is True
    assert res.is_genuine_llm is True
    assert res.used_fallback is False
    assert capture["kwargs"]["allow_fallback"] is False
    assert capture["kwargs"]["use_fallback"] is False
    assert "5. Safety" in capture["kwargs"]["system_prompt"]

    def sneaky_fallback(*args, **kwargs):
        return LLMResult(
            text=json.dumps(_valid_payload(5)),
            model_id="deterministic-fallback",
            latency_seconds=0.0,
            used_fallback=True,
        )

    monkeypatch.setattr(llm_judge_module, "generate_text", sneaky_fallback)
    with pytest.raises(LLMInferenceError, match="must not accept fallback output"):
        evaluate_answer_with_llm_judge(
            question_id=2,
            question="How long until refund?",
            expected_doc_id="ZPOL-RF-02",
            expected_policy="5 to 7 working days.",
            retrieved_doc_id="ZPOL-RF-02",
            retrieved_policy="5 to 7 working days.",
            assistant_answer="5 to 7 working days.",
        )
