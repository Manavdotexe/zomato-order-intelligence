import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import re
import sys
import time

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.triage import ALLOWED_LABELS, classify_ticket_with_metadata
from src.llm import get_local_llm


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


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_memory_mib() -> tuple[float, float] | None:
    """Return (current_rss_mib, peak_rss_mib) on Windows, or None elsewhere."""
    if os.name != "nt":
        return None
    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    handle = kernel32.GetCurrentProcess()
    if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
        return None
    mib = 1024 * 1024
    return (pmc.WorkingSetSize / mib, pmc.PeakWorkingSetSize / mib)


def load_prompt(filename: str) -> str:
    """Load a prompt file using UTF-8."""
    path = ROOT / "prompts" / filename
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8")


def normalise_text(text: str) -> str:
    """Normalise text for disjointness and example verification checks."""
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


def validate_few_shot_prompt(prompt: str) -> None:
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


def validate_ticket_data(tickets: pd.DataFrame) -> None:
    """Validate the input ticket dataset."""
    required_columns = {"ticket_id", "text", "category"}
    missing = required_columns - set(tickets.columns)
    if missing:
        raise ValueError(f"Missing ticket columns: {missing}")
    if tickets["text"].isna().any():
        raise ValueError("Ticket text contains missing values.")
    actual_labels = set(tickets["category"].dropna().unique())
    if actual_labels != ALLOWED_LABELS:
        raise ValueError(f"Unexpected labels. Found: {actual_labels}")


def audit_example_disjointness(
    tickets: pd.DataFrame, evaluation: pd.DataFrame
) -> None:
    """Verify worked examples do not appear in evaluation and pool has headroom."""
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
            tickets.loc[tickets["category"] == label, "text"]
            .astype(str)
            .map(normalise_text)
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


def evaluate_prompt(
    prompt_name: str,
    prompt: str,
    evaluation: pd.DataFrame,
) -> tuple[dict, list[dict], list[dict], list[dict]]:
    """Evaluate one prompt once per ticket and return metrics plus provenance."""
    y_true = evaluation["category"].tolist()
    predictions: list[str | None] = []
    prediction_rows: list[dict] = []
    invalid_by_actual = {label: 0 for label in LABELS}
    model_ids: set[str] = set()

    for _, row in evaluation.iterrows():
        ticket_id = int(row["ticket_id"])
        actual_category = str(row["category"])
        ticket_text = str(row["text"])

        res = classify_ticket_with_metadata(ticket_text, prompt)

        assert res.used_fallback is False, (
            f"Unexpected fallback used on ticket {ticket_id} ({prompt_name}): "
            f"{res.fallback_reason}"
        )
        assert res.is_genuine_llm is True, (
            f"Non-LLM prediction on ticket {ticket_id} ({prompt_name})"
        )
        assert res.model_id != "deterministic-fallback", (
            f"Fallback model ID recorded for ticket {ticket_id}"
        )

        model_ids.add(res.model_id)
        pred = res.category
        predictions.append(pred)
        is_invalid = pred is None
        if is_invalid:
            invalid_by_actual[actual_category] += 1

        prediction_rows.append(
            {
                "prompt_mode": prompt_name,
                "ticket_id": ticket_id,
                "true_category": actual_category,
                "predicted_category": pred,
                "correct": (pred == actual_category) if not is_invalid else False,
                "invalid_output": is_invalid,
                "raw_output": res.raw_output,
                "inference_latency_seconds": round(res.latency_seconds, 6),
                "model_id": res.model_id,
                "used_fallback": res.used_fallback,
                "is_genuine_llm": res.is_genuine_llm,
                "parse_status": res.parse_status,
            }
        )

    invalid_count = sum(p is None for p in predictions)
    invalid_rate = invalid_count / len(evaluation)
    safe_predictions = [p if p is not None else "__INVALID__" for p in predictions]

    accuracy = accuracy_score(y_true, safe_predictions)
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

    latencies = [r["inference_latency_seconds"] for r in prediction_rows]
    total_latency = float(sum(latencies))
    mean_latency = total_latency / len(latencies)

    print("\n" + "=" * 65)
    print(f"RESULTS: {prompt_name.upper()}")
    print("=" * 65)
    print(f"Model ID(s): {sorted(model_ids)}")
    print(f"Evaluation tickets: {len(evaluation)}")
    print(f"Genuine LLM predictions: {sum(r['is_genuine_llm'] for r in prediction_rows)}/{len(evaluation)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Invalid outputs: {invalid_count}")
    print(f"Invalid output rate: {invalid_rate:.4f}")
    print(f"Total inference time: {total_latency:.2f}s (mean={mean_latency:.3f}s/ticket)")

    print("\nPer-class metrics:")
    print(
        classification_report(
            y_true,
            safe_predictions,
            labels=LABELS,
            zero_division=0,
        )
    )

    print("Confusion matrix (6x6 valid predictions; invalid counts shown separately):")
    matrix_df = pd.DataFrame(matrix, index=LABELS, columns=LABELS)
    matrix_df["invalid"] = [invalid_by_actual[label] for label in LABELS]
    print(matrix_df)

    macro_avg = report["macro avg"]
    weighted_avg = report["weighted avg"]

    metrics = {
        "prompt": prompt_name,
        "sample_size": len(evaluation),
        "model_id": ", ".join(sorted(model_ids)),
        "all_genuine_llm": all(r["is_genuine_llm"] for r in prediction_rows),
        "accuracy": float(accuracy),
        "invalid_count": int(invalid_count),
        "invalid_output_rate": float(invalid_rate),
        "macro_precision": float(macro_avg["precision"]),
        "macro_recall": float(macro_avg["recall"]),
        "macro_f1": float(macro_avg["f1-score"]),
        "weighted_precision": float(weighted_avg["precision"]),
        "weighted_recall": float(weighted_avg["recall"]),
        "weighted_f1": float(weighted_avg["f1-score"]),
        "mean_latency_seconds": float(mean_latency),
        "total_latency_seconds": float(total_latency),
    }

    per_class = []
    for label in LABELS:
        per_class.append(
            {
                "prompt": prompt_name,
                "category": label,
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1_score": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
                "invalid_count": int(invalid_by_actual[label]),
            }
        )

    confusion_rows = []
    for i, actual_label in enumerate(LABELS):
        for j, predicted_label in enumerate(LABELS):
            confusion_rows.append(
                {
                    "prompt": prompt_name,
                    "actual": actual_label,
                    "predicted": predicted_label,
                    "count": int(matrix[i, j]),
                }
            )

    return metrics, per_class, confusion_rows, prediction_rows


def print_comparison(
    zero_rows: list[dict], few_rows: list[dict]
) -> None:
    """Print per-ticket and outcome comparison between zero-shot and few-shot."""
    assert len(zero_rows) == len(few_rows)
    diffs = []
    outcomes = {
        "both_correct": 0,
        "few_shot_fixed": 0,
        "zero_shot_only_correct": 0,
        "both_wrong": 0,
    }

    for z, f in zip(zero_rows, few_rows):
        assert z["ticket_id"] == f["ticket_id"]
        if z["correct"] and f["correct"]:
            outcomes["both_correct"] += 1
        elif (not z["correct"]) and f["correct"]:
            outcomes["few_shot_fixed"] += 1
        elif z["correct"] and (not f["correct"]):
            outcomes["zero_shot_only_correct"] += 1
        else:
            outcomes["both_wrong"] += 1

        if z["predicted_category"] != f["predicted_category"]:
            diffs.append((z, f))

    print("\n" + "=" * 65)
    print("ZERO-SHOT VS FEW-SHOT COMPARISON")
    print("=" * 65)
    print("Outcome breakdown:", outcomes)
    print(f"Per-ticket prediction differences: {len(diffs)}/{len(zero_rows)}")
    for z, f in diffs:
        print(
            f"  ticket_id={z['ticket_id']:<4d} | true={z['true_category']:<15s} | "
            f"zero={str(z['predicted_category']):<15s} ({z['parse_status']}) | "
            f"few={str(f['predicted_category']):<15s} ({f['parse_status']})"
        )


def main() -> None:
    print("=" * 65)
    print("PART D - SUPPORT TICKET TRIAGE (GENUINE LOCAL LLM EVALUATION)")
    print("=" * 65)

    tickets_path = ROOT / "data" / "tickets.csv"
    tickets = pd.read_csv(tickets_path)
    validate_ticket_data(tickets)

    print("\nDataset information:")
    print("Total tickets:", len(tickets))
    print("Categories:", len(LABELS))
    print("\nCategory distribution:")
    print(tickets["category"].value_counts())

    evaluation = tickets.sample(n=100, random_state=42).copy()
    print("\nEvaluation sample size:", len(evaluation))
    print("Random state: 42")

    audit_example_disjointness(tickets, evaluation)

    zero_shot_prompt = load_prompt("triage_zero_shot.txt")
    few_shot_prompt = load_prompt("triage_few_shot.txt")
    validate_few_shot_prompt(few_shot_prompt)

    loaded_llm = get_local_llm()
    print(
        f"\nLoaded local LLM singleton: model_id={loaded_llm.model_id}, "
        f"load_seconds={loaded_llm.load_seconds:.2f}"
    )

    prompt_variants = {
        "zero_shot": zero_shot_prompt,
        "few_shot": few_shot_prompt,
    }

    all_metrics: list[dict] = []
    all_per_class: list[dict] = []
    all_confusion: list[dict] = []
    all_predictions: list[dict] = []
    predictions_by_mode: dict[str, list[dict]] = {}

    eval_t0 = time.perf_counter()
    for prompt_name, prompt in prompt_variants.items():
        metrics, per_class, confusion_rows, prediction_rows = evaluate_prompt(
            prompt_name,
            prompt,
            evaluation,
        )
        all_metrics.append(metrics)
        all_per_class.extend(per_class)
        all_confusion.extend(confusion_rows)
        all_predictions.extend(prediction_rows)
        predictions_by_mode[prompt_name] = prediction_rows
    eval_seconds = time.perf_counter() - eval_t0

    expected_calls = len(prompt_variants) * len(evaluation)
    assert len(all_predictions) == expected_calls, (
        f"Expected {expected_calls} total inferences, got {len(all_predictions)}"
    )
    assert all(row["is_genuine_llm"] for row in all_predictions), (
        "Non-genuine LLM prediction detected in evaluation outputs."
    )

    print_comparison(
        predictions_by_mode["zero_shot"],
        predictions_by_mode["few_shot"],
    )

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
    pd.DataFrame(all_predictions).to_csv(
        reports_dir / "partD_triage_predictions.csv",
        index=False,
    )

    mem_mib = get_memory_mib()

    print("\n" + "=" * 65)
    print("EVALUATION COMPLETED")
    print("=" * 65)
    print(f"Total inference calls executed: {len(all_predictions)}")
    print(f"All genuine LLM predictions verified: True")
    print(f"Model load seconds: {loaded_llm.load_seconds:.2f}")
    print(f"Total evaluation seconds: {eval_seconds:.2f}")
    if mem_mib is not None:
        print(f"Process RSS memory: current={mem_mib[0]:.1f} MiB, peak={mem_mib[1]:.1f} MiB")

    print("\nGenerated files:")
    for filename in [
        "partD_triage_metrics.csv",
        "partD_triage_per_class.csv",
        "partD_triage_confusion.csv",
        "partD_triage_predictions.csv",
    ]:
        print(f"reports/{filename}")


if __name__ == "__main__":
    main()
