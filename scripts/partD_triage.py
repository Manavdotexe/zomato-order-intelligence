
import sys
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.triage import ALLOWED_LABELS, classify_ticket


LABELS = [
    "refund",
    "wrong_item",
    "payment_failure",
    "account",
    "delivery_delay",
    "food_quality",
]

# These examples must match the six examples in triage_few_shot.txt.
EXAMPLES = {
    "refund": (
        "The restaurant confirmed my cancellation but the money "
        "has not returned."
    ),
    "wrong_item": (
        "I ordered vegetable noodles but received a chicken dish."
    ),
    "payment_failure": (
        "My bank shows a debit but the checkout says the "
        "transaction did not complete."
    ),
    "account": (
        "The app keeps rejecting my password when I try to sign in."
    ),
    "delivery_delay": (
        "The delivery person has not arrived and the estimated "
        "time keeps increasing."
    ),
    "food_quality": (
        "The food arrived spoiled and had an unpleasant smell."
    ),
}


def load_prompt(filename):
    """Load a prompt file using UTF-8."""
    path = ROOT / "prompts" / filename

    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")

    return path.read_text(encoding="utf-8")


def normalise_text(text):
    """
    Normalise text for comparison.

    Handles whitespace and common quotation mark differences.
    """
    text = text.lower()

    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    text = re.sub(r"\s+", " ", text)
    return text.strip()


def validate_few_shot_prompt(prompt):
    """Verify all six worked examples appear in the prompt."""
    normalised_prompt = normalise_text(prompt)

    print("\nFew-shot prompt validation:")

    for label, example_text in EXAMPLES.items():
        normalised_example = normalise_text(example_text)

        if normalised_example not in normalised_prompt:
            raise AssertionError(
                f"Few-shot example missing or different: {label}\n"
                f"Expected: {example_text}"
            )

        print(f"PASS: {label}")

    print("All six examples verified.")


def validate_ticket_data(tickets):
    """Validate the input dataset."""
    required_columns = {"ticket_id", "text", "category"}

    missing = required_columns - set(tickets.columns)

    if missing:
        raise ValueError(f"Missing ticket columns: {missing}")

    if tickets["text"].isna().any():
        raise ValueError("Ticket text contains missing values.")

    actual_labels = set(tickets["category"].dropna().unique())

    if actual_labels != ALLOWED_LABELS:
        raise ValueError(
            f"Unexpected labels. Found: {actual_labels}"
        )


def audit_example_disjointness(tickets, evaluation):
    """
    Verify:
    1. Few-shot example texts do not occur in evaluation.
    2. At least 11 unused distinct ticket texts remain per category.
    """
    evaluation_texts = set(
        evaluation["text"].astype(str).map(normalise_text)
    )

    print("\nFew-shot text-disjointness audit:")

    for label, example_text in EXAMPLES.items():

        normalised_example = normalise_text(example_text)

        assert normalised_example not in evaluation_texts, (
            f"Few-shot example overlaps evaluation: {label}"
        )

        category_texts = set(
            tickets.loc[
                tickets["category"] == label,
                "text"
            ].astype(str).map(normalise_text)
        )

        unused_texts = category_texts - evaluation_texts

        print(
            f"{label:18s} "
            f"distinct={len(category_texts):3d} "
            f"unused={len(unused_texts):3d}"
        )

        assert len(unused_texts) >= 11, (
            f"Fewer than 11 unused distinct texts for {label}"
        )

    print("Text-disjointness checks passed.")


def evaluate_prompt(prompt_name, prompt, evaluation):
    """Evaluate one prompt on the common evaluation sample."""

    y_true = evaluation["category"].tolist()

    predictions = []

    for ticket_text in evaluation["text"].tolist():
        prediction = classify_ticket(ticket_text, prompt)
        predictions.append(prediction)

    invalid_count = sum(
        prediction is None for prediction in predictions
    )

    invalid_rate = invalid_count / len(evaluation)

    # Invalid outputs are counted as incorrect.
    safe_predictions = [
        prediction if prediction is not None else "__INVALID__"
        for prediction in predictions
    ]

    accuracy = accuracy_score(
        y_true,
        safe_predictions
    )

    report = classification_report(
        y_true,
        safe_predictions,
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_true,
        safe_predictions,
        labels=LABELS,
    )

    print("\n" + "=" * 65)
    print(f"RESULTS: {prompt_name.upper()}")
    print("=" * 65)

    print(f"Evaluation tickets: {len(evaluation)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Invalid outputs: {invalid_count}")
    print(f"Invalid output rate: {invalid_rate:.4f}")

    print("\nPer-class metrics:")

    print(
        classification_report(
            y_true,
            safe_predictions,
            labels=LABELS,
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print("Rows = actual category")
    print("Columns = predicted category")

    print(
        pd.DataFrame(
            matrix,
            index=LABELS,
            columns=LABELS,
        )
    )

    metrics = {
        "prompt": prompt_name,
        "sample_size": len(evaluation),
        "accuracy": accuracy,
        "invalid_count": invalid_count,
        "invalid_output_rate": invalid_rate,
    }

    per_class = []

    for label in LABELS:
        per_class.append({
            "prompt": prompt_name,
            "category": label,
            "precision": report[label]["precision"],
            "recall": report[label]["recall"],
            "f1_score": report[label]["f1-score"],
            "support": report[label]["support"],
        })

    confusion_rows = []

    for i, actual_label in enumerate(LABELS):
        for j, predicted_label in enumerate(LABELS):
            confusion_rows.append({
                "prompt": prompt_name,
                "actual": actual_label,
                "predicted": predicted_label,
                "count": int(matrix[i, j]),
            })

    return metrics, per_class, confusion_rows


def main():

    print("=" * 65)
    print("PART D - SUPPORT TICKET TRIAGE")
    print("=" * 65)

    # 1. Load ticket data.
    tickets_path = ROOT / "data" / "tickets.csv"

    tickets = pd.read_csv(tickets_path)

    validate_ticket_data(tickets)

    print("\nDataset information:")
    print("Total tickets:", len(tickets))
    print("Categories:", len(LABELS))

    print("\nCategory distribution:")
    print(tickets["category"].value_counts())

    # 2. Create one fixed evaluation sample.
    evaluation = tickets.sample(
        n=100,
        random_state=42
    ).copy()

    print("\nEvaluation sample size:", len(evaluation))
    print("Random state: 42")

    # 3. Verify example/evaluation separation.
    audit_example_disjointness(
        tickets,
        evaluation
    )

    # 4. Load both prompt files.
    zero_shot_prompt = load_prompt(
        "triage_zero_shot.txt"
    )

    few_shot_prompt = load_prompt(
        "triage_few_shot.txt"
    )

    # 5. Validate few-shot examples.
    validate_few_shot_prompt(
        few_shot_prompt
    )

    # 6. Evaluate both prompts on exactly the same tickets.
    prompt_variants = {
        "zero_shot": zero_shot_prompt,
        "few_shot": few_shot_prompt,
    }

    all_metrics = []
    all_per_class = []
    all_confusion = []

    for prompt_name, prompt in prompt_variants.items():

        metrics, per_class, confusion_rows = (
            evaluate_prompt(
                prompt_name,
                prompt,
                evaluation,
            )
        )

        all_metrics.append(metrics)
        all_per_class.extend(per_class)
        all_confusion.extend(confusion_rows)

    # 7. Save reports.
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)

    pd.DataFrame(all_metrics).to_csv(
        reports_dir / "partD_triage_metrics.csv",
        index=False,
    )

    pd.DataFrame(all_per_class).to_csv(
        reports_dir / "partD_triage_per_class.csv",
        index=False,
    )

    pd.DataFrame(all_confusion).to_csv(
        reports_dir / "partD_triage_confusion.csv",
        index=False,
    )

    # 8. Save predictions for traceability.
    prediction_rows = []

    for prompt_name, prompt in prompt_variants.items():

        for _, row in evaluation.iterrows():

            prediction = classify_ticket(
                row["text"],
                prompt
            )

            prediction_rows.append({
                "prompt": prompt_name,
                "ticket_id": row["ticket_id"],
                "text": row["text"],
                "actual_category": row["category"],
                "predicted_category": prediction,
                "correct": (
                    prediction == row["category"]
                    if prediction is not None
                    else False
                ),
                "invalid_output": prediction is None,
            })

    pd.DataFrame(prediction_rows).to_csv(
        reports_dir / "partD_triage_predictions.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("EVALUATION COMPLETED")
    print("=" * 65)

    print("\nGenerated files:")

    for filename in [
        "partD_triage_metrics.csv",
        "partD_triage_per_class.csv",
        "partD_triage_confusion.csv",
        "partD_triage_predictions.csv",
    ]:
        print(f"reports/{filename}")

    print(
        "\nIMPORTANT: Both prompt variants currently use "
        "the same deterministic rule-based fallback."
    )

    print(
        "Therefore, identical metrics do not demonstrate "
        "that few-shot prompting has no effect on an LLM."
    )


if __name__ == "__main__":
    main()
