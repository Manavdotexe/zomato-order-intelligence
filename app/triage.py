
import json
import re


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


def classify_ticket(text: str, prompt: str) -> str | None:
    """
    Classify one ticket and validate the JSON response.

    Args:
        text: Customer ticket text.
        prompt: Contents of the selected prompt file.

    Returns:
        A valid category label, or None if output is invalid.
    """
    if not isinstance(text, str) or not text.strip():
        return None

    if not isinstance(prompt, str) or not prompt.strip():
        return None

    # Model-generation boundary:
    # Replace this function with deterministic model.generate()
    # when sufficient memory is available.
    raw_output = _fallback_generate(text)

    try:
        parsed = json.loads(raw_output)
    except (json.JSONDecodeError, TypeError):
        return None

    if not isinstance(parsed, dict):
        return None

    if set(parsed.keys()) != {"category"}:
        return None

    label = parsed["category"]

    if not isinstance(label, str) or label not in ALLOWED_LABELS:
        return None

    return label
