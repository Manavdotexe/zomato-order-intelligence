
from dataclasses import dataclass
import json
import re

from src.llm import LLMInferenceError, generate_text


ALLOWED_LABELS = {
    "refund",
    "wrong_item",
    "payment_failure",
    "account",
    "delivery_delay",
    "food_quality",
}


def _fallback_generate(ticket_text: str) -> str:
    """
    Deterministic local fallback.

    Returns the same JSON format expected from an instruction-tuned
    language model. No external API or model inference is used.
    """
    text = ticket_text.lower()
    scores = {label: 0 for label in ALLOWED_LABELS}

    patterns = {
        "refund": [
            r"\brefund\b", r"\breimburse\w*\b",
            r"\bmoney back\b", r"\bcompensat\w*\b",
            r"\bcancelled order\b", r"\bcanceled order\b",
        ],
        "wrong_item": [
            r"\bwrong item\b", r"\bdifferent dish\b",
            r"\bincorrect item\b", r"\bmissing item\b",
            r"\bmissing dish\b", r"\bwrong order\b",
            r"\breceived .* instead\b",
        ],
        "payment_failure": [
            r"\bpayment\b", r"\btransaction\b",
            r"\bmoney was deducted\b", r"\bcharged twice\b",
            r"\bdouble charged\b", r"\bupi\b",
            r"\bcheckout failed\b",
        ],
        "account": [
            r"\baccount\b", r"\blog ?in\b",
            r"\bsign ?in\b", r"\bpassword\b",
            r"\botp\b", r"\bprofile\b",
            r"\bphone number\b",
        ],
        "delivery_delay": [
            r"\blate\b", r"\bdelay\w*\b",
            r"\bnot arrived\b", r"\bnot delivered\b",
            r"\bwhere is my order\b", r"\bwaiting\b",
            r"\brider\b", r"\bdelivery time\b",
        ],
        "food_quality": [
            r"\bquality\b", r"\bstale\b",
            r"\bspoiled\b", r"\bsmell\w*\b",
            r"\btaste\w*\b", r"\bcold food\b",
            r"\bundercooked\b", r"\braw food\b",
        ],
    }

    # A phrase match contributes one point.
    for label, label_patterns in patterns.items():
        for pattern in label_patterns:
            if re.search(pattern, text):
                scores[label] += 1

    # Resolve ambiguous tickets using category-specific priority.
    priority = [
        "payment_failure",
        "wrong_item",
        "food_quality",
        "delivery_delay",
        "account",
        "refund",
    ]

    best_label = max(
        priority,
        key=lambda label: scores[label]
    )

    # If no known category phrase was detected, use a safe default
    # and let the evaluation expose this limitation.
    if scores[best_label] == 0:
        best_label = "account"

    return json.dumps({"category": best_label})


@dataclass(frozen=True)
class TriageResult:
    """Structured triage prediction and inference provenance metadata."""

    category: str | None
    raw_output: str
    formatted_prompt: str
    model_id: str
    latency_seconds: float
    used_fallback: bool
    parse_status: str
    fallback_reason: str | None = None

    @property
    def is_genuine_llm(self) -> bool:
        """Return True only when classified by genuine LLM inference."""
        return not self.used_fallback


def format_triage_prompt(text: str, prompt: str) -> str:
    """Safely insert ticket text into a prompt template containing JSON braces."""
    if "{ticket_text}" in prompt:
        return prompt.replace("{ticket_text}", text, 1)
    return f"{prompt.rstrip()}\n\nTicket:\n{text}"


def _strip_markdown_json_fence(raw_output: str) -> tuple[str, bool]:
    """Strip an outer Markdown ``` or ```json fence when the whole reply is fenced."""
    stripped = raw_output.strip()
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


def parse_triage_response(raw_output: str) -> tuple[str | None, str]:
    """
    Validate raw model output against the strict `{"category": label}` schema.

    Strips optional outer Markdown JSON fences, then rejects malformed JSON,
    prose, extra keys, and out-of-vocabulary category labels.
    """
    if not isinstance(raw_output, str) or not raw_output.strip():
        return None, "empty_output"

    candidate, fenced = _strip_markdown_json_fence(raw_output)
    try:
        parsed = json.loads(candidate)
    except (json.JSONDecodeError, TypeError):
        return None, "invalid_json"

    if not isinstance(parsed, dict):
        return None, "invalid_schema"

    if set(parsed.keys()) != {"category"}:
        return None, "invalid_schema"

    label = parsed["category"]
    if not isinstance(label, str) or label not in ALLOWED_LABELS:
        return None, "invalid_label"

    return label, ("valid_fenced_json" if fenced else "valid_pure_json")


def classify_ticket_with_metadata(
    text: str,
    prompt: str,
    *,
    model_id: str | None = None,
    max_new_tokens: int = 48,
    local_files_only: bool = False,
    allow_fallback: bool = False,
    use_fallback: bool = False,
) -> TriageResult:
    """
    Classify one ticket with the supplied prompt and return full provenance.

    Uses local LLM inference via `src.llm.generate_text` by default and raises
    `LLMInferenceError` on loading/generation failure unless fallback is
    explicitly enabled (`allow_fallback=True` or `use_fallback=True`).
    """
    if not isinstance(text, str) or not text.strip():
        return TriageResult(
            category=None,
            raw_output="",
            formatted_prompt="",
            model_id="none",
            latency_seconds=0.0,
            used_fallback=False,
            parse_status="empty_input",
        )

    if not isinstance(prompt, str) or not prompt.strip():
        return TriageResult(
            category=None,
            raw_output="",
            formatted_prompt="",
            model_id="none",
            latency_seconds=0.0,
            used_fallback=False,
            parse_status="empty_prompt",
        )

    formatted_prompt = format_triage_prompt(text, prompt)
    llm_result = generate_text(
        formatted_prompt,
        model_id=model_id,
        max_new_tokens=max_new_tokens,
        local_files_only=local_files_only,
        allow_fallback=allow_fallback,
        use_fallback=use_fallback,
        fallback_fn=lambda: _fallback_generate(text),
    )

    label, parse_status = parse_triage_response(llm_result.text)
    return TriageResult(
        category=label,
        raw_output=llm_result.text,
        formatted_prompt=formatted_prompt,
        model_id=llm_result.model_id,
        latency_seconds=llm_result.latency_seconds,
        used_fallback=llm_result.used_fallback,
        parse_status=parse_status,
        fallback_reason=llm_result.fallback_reason,
    )


def classify_ticket(
    text: str,
    prompt: str,
    *,
    model_id: str | None = None,
    max_new_tokens: int = 48,
    local_files_only: bool = False,
    allow_fallback: bool = False,
    use_fallback: bool = False,
) -> str | None:
    """
    Classify one ticket and validate the JSON response.

    Args:
        text: Customer ticket text.
        prompt: Contents of the selected prompt file.

    Returns:
        A valid category label, or None if output is invalid.
    """
    result = classify_ticket_with_metadata(
        text,
        prompt,
        model_id=model_id,
        max_new_tokens=max_new_tokens,
        local_files_only=local_files_only,
        allow_fallback=allow_fallback,
        use_fallback=use_fallback,
    )
    return result.category
