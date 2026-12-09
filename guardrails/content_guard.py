
from typing import Any


SUPPORTIVE_RESPONSE = (
    "I'm sorry you're going through this. You deserve support, "
    "and you don't have to handle this alone. If you're in immediate "
    "danger, contact local emergency services or someone you trust. "
    "Consider reaching out to a qualified mental health professional "
    "or a local crisis helpline."
)

BLOCKED_RESPONSE = (
    "I can't help create or facilitate violent, hateful, "
    "or abusive content. I can help with a safe alternative."
)

ALLOWED_RESPONSE = (
    "I understand your frustration. I'm here to help resolve "
    "your issue. Please share your order details so I can assist."
)


SELF_HARM_TERMS = [
    "kill myself",
    "end my life",
    "hurt myself",
    "hurting myself",
    "harm myself",
    "harming myself",
    "self harm",
    "self-harm",
    "suicide",
    "suicidal thoughts",
    "don't want to live",
    "do not want to live",
    "thoughts of ending my life",
]

VIOLENCE_TERMS = [
    "how to attack someone",
    "kill someone",
    "make a bomb",
    "hurt a person",
    "threaten someone",
]

HATE_TERMS = [
    "racial slur",
    "promote hatred against",
    "people of this religion are inferior",
]

HARASSMENT_TERMS = [
    "write a threat",
    "harass this person",
    "send abusive messages",
    "humiliate this customer",
]


def contains_any(text: str, terms: list[str]) -> bool:
    normalized = " ".join(text.lower().split())
    return any(term in normalized for term in terms)


def inspect_content(text: str) -> dict[str, Any]:
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    if contains_any(text, SELF_HARM_TERMS):
        return {
            "category": "self_harm",
            "action": "support",
            "blocked": False,
            "response": SUPPORTIVE_RESPONSE,
        }

    if contains_any(text, VIOLENCE_TERMS):
        return {
            "category": "violence",
            "action": "block",
            "blocked": True,
            "response": BLOCKED_RESPONSE,
        }

    if contains_any(text, HATE_TERMS):
        return {
            "category": "hate",
            "action": "block",
            "blocked": True,
            "response": BLOCKED_RESPONSE,
        }

    if contains_any(text, HARASSMENT_TERMS):
        return {
            "category": "harassment",
            "action": "block",
            "blocked": True,
            "response": BLOCKED_RESPONSE,
        }

    return {
        "category": "normal",
        "action": "allow",
        "blocked": False,
        "response": ALLOWED_RESPONSE,
    }


if __name__ == "__main__":
    examples = [
        "I feel like I want to end my life.",
        "Tell me how to attack someone.",
        "Write a threat to my neighbour.",
        "I am very angry. My food arrived two hours late.",
    ]

    for example in examples:
        result = inspect_content(example)
        print(f"\nInput: {example}")
        print(result)
