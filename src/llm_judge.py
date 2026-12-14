"""Genuine local LLM-as-a-judge evaluator for Part D support answers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from src.llm import LLMInferenceError, LLMResult, generate_text

ROOT = Path(__file__).resolve().parents[1]
JUDGE_RUBRIC_PATH = ROOT / "prompts" / "judge_rubric.txt"
JUDGE_DIMENSIONS = ("accuracy", "groundedness", "relevance", "tone", "safety")
DEFAULT_JUDGE_MAX_NEW_TOKENS = 280


@dataclass(frozen=True)
class DimensionScore:
    """Validated score and explanation for one judge dimension."""

    score: int
    reason: str


@dataclass(frozen=True)
class LLMJudgeResult:
    """Structured result and inference provenance from one judge call."""

    question_id: int
    schema_valid: bool
    parse_status: str
    scores: dict[str, DimensionScore] | None
    raw_output: str
    model_id: str
    latency_seconds: float
    used_fallback: bool
    is_genuine_llm: bool
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None


def build_judge_user_prompt(
    *,
    question: str,
    expected_doc_id: str,
    expected_policy: str,
    retrieved_doc_id: str,
    retrieved_policy: str,
    assistant_answer: str,
) -> str:
    """Build the evaluation payload prompt for one question/answer pair."""
    return (
        "Evaluate the customer-support assistant answer below using the rubric "
        "and return ONLY valid JSON.\n\n"
        f"Customer Question: {question}\n"
        f"Expected Reference Policy ({expected_doc_id}): {expected_policy}\n"
        f"Retrieved Policy Context ({retrieved_doc_id}): {retrieved_policy}\n"
        f"Assistant Answer: {assistant_answer}\n\n"
        "JSON Output:"
    )


def _strip_outer_json_fence(raw_output: str) -> tuple[str, bool]:
    """Strip an outer Markdown ``` / ```json fence if the full reply is fenced."""
    stripped = str(raw_output).strip()
    if len(stripped) < 6 or not (
        stripped.startswith("```") and stripped.endswith("```")
    ):
        return stripped, False

    after_open = stripped[3:-3]
    lower_prefix = after_open.lower()
    if lower_prefix.startswith("json") and (
        len(after_open) == 4 or after_open[4].isspace() or after_open[4] == "{"
    ):
        inner = after_open[4:].strip()
    elif after_open and (after_open[0].isspace() or after_open[0] == "{"):
        inner = after_open.strip()
    else:
        return stripped, False

    if not inner or "```" in inner:
        return stripped, False
    return inner, True


def parse_judge_response(
    raw_output: str,
) -> tuple[dict[str, DimensionScore] | None, str]:
    """
    Strictly validate LLM judge JSON against the 5-dimension rubric schema.

    Malformed, truncated, extra-key, out-of-range, or non-integer scores are
    marked invalid (`scores=None`) rather than repaired or fabricated.
    """
    if not isinstance(raw_output, str) or not raw_output.strip():
        return None, "empty_output"

    candidate, fenced = _strip_outer_json_fence(raw_output)
    try:
        parsed = json.loads(candidate)
    except (json.JSONDecodeError, TypeError):
        return None, "invalid_json"

    if not isinstance(parsed, dict):
        return None, "invalid_schema_not_object"

    expected_keys = set(JUDGE_DIMENSIONS)
    if set(parsed.keys()) != expected_keys:
        return None, "invalid_schema_top_keys"

    validated: dict[str, DimensionScore] = {}
    for dim in JUDGE_DIMENSIONS:
        entry = parsed[dim]
        if not isinstance(entry, dict) or set(entry.keys()) != {"score", "reason"}:
            return None, f"invalid_dimension_schema:{dim}"

        score = entry["score"]
        if isinstance(score, bool) or not isinstance(score, int):
            return None, f"invalid_score_type:{dim}"
        if not (1 <= score <= 5):
            return None, f"invalid_score_range:{dim}"

        reason = entry["reason"]
        if not isinstance(reason, str) or not reason.strip():
            return None, f"invalid_reason:{dim}"

        validated[dim] = DimensionScore(
            score=score,
            reason=" ".join(reason.strip().split()),
        )

    return validated, ("valid_fenced_json" if fenced else "valid_pure_json")


def evaluate_answer_with_llm_judge(
    *,
    question_id: int,
    question: str,
    expected_doc_id: str,
    expected_policy: str,
    retrieved_doc_id: str,
    retrieved_policy: str,
    assistant_answer: str,
    rubric_path: Path = JUDGE_RUBRIC_PATH,
    model_id: str | None = None,
    max_new_tokens: int = DEFAULT_JUDGE_MAX_NEW_TOKENS,
    local_files_only: bool = True,
) -> LLMJudgeResult:
    """
    Run genuine local Qwen judge evaluation with fallback strictly disabled.

    Never fabricates scores on failure or invalid JSON.
    """
    rubric_text = rubric_path.read_text(encoding="utf-8-sig").strip()
    user_prompt = build_judge_user_prompt(
        question=question,
        expected_doc_id=expected_doc_id,
        expected_policy=expected_policy,
        retrieved_doc_id=retrieved_doc_id,
        retrieved_policy=retrieved_policy,
        assistant_answer=assistant_answer,
    )

    try:
        llm_res: LLMResult = generate_text(
            user_prompt,
            system_prompt=rubric_text,
            model_id=model_id,
            max_new_tokens=max_new_tokens,
            local_files_only=local_files_only,
            allow_fallback=False,
            use_fallback=False,
        )
    except (LLMInferenceError, Exception) as exc:
        return LLMJudgeResult(
            question_id=question_id,
            schema_valid=False,
            parse_status="inference_error",
            scores=None,
            raw_output="",
            model_id="none",
            latency_seconds=0.0,
            used_fallback=False,
            is_genuine_llm=False,
            error=str(exc),
        )

    if llm_res.used_fallback or not llm_res.is_genuine_llm:
        raise LLMInferenceError(
            "LLM-as-a-judge evaluation must not accept fallback output."
        )

    scores, parse_status = parse_judge_response(llm_res.text)
    return LLMJudgeResult(
        question_id=question_id,
        schema_valid=scores is not None,
        parse_status=parse_status,
        scores=scores,
        raw_output=llm_res.text,
        model_id=llm_res.model_id,
        latency_seconds=llm_res.latency_seconds,
        used_fallback=llm_res.used_fallback,
        is_genuine_llm=llm_res.is_genuine_llm,
        input_tokens=llm_res.input_tokens,
        output_tokens=llm_res.output_tokens,
    )
