"""Privacy-safe summary utility for FastAPI JSONL prediction logs."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = PROJECT_ROOT / "logs" / "predictions.jsonl"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "cancel_threshold.json"

ETA_ENDPOINTS = {"/predict/eta"}
CANCEL_ENDPOINTS = {"/predict/cancel-risk", "/predict/cancellation"}


def load_cancel_threshold(threshold_path: Path = THRESHOLD_PATH) -> float:
    """Load the active cancellation threshold from models/cancel_threshold.json."""
    if not threshold_path.exists():
        raise FileNotFoundError(
            f"Cancellation threshold configuration not found: {threshold_path}"
        )
    with open(threshold_path, "r", encoding="utf-8") as file:
        config = json.load(file)
    return float(config["threshold"])


def load_predictions(log_path: Path = LOG_PATH) -> tuple[list[dict[str, Any]], int]:
    """
    Load privacy-minimised JSONL prediction records.

    Returns (valid_json_objects, malformed_line_count). Blank lines are ignored.
    """
    if not log_path.exists():
        raise FileNotFoundError(f"Prediction log not found: {log_path}")

    records: list[dict[str, Any]] = []
    malformed_lines = 0

    with open(log_path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                malformed_lines += 1
                print(f"Warning: Invalid JSON at line {line_number}")
                continue

            if not isinstance(parsed, dict):
                malformed_lines += 1
                print(f"Warning: Non-object JSON record at line {line_number}")
                continue

            records.append(parsed)

    return records, malformed_lines


def _to_finite_float(value: Any) -> float | None:
    """Return finite float or None if value is missing, boolean, or non-finite."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def summarize_predictions(
    records: list[dict[str, Any]],
    *,
    malformed_lines: int = 0,
    cancel_threshold: float | None = None,
) -> dict[str, Any]:
    """
    Summarize the six-field privacy-safe prediction log schema:
    timestamp_utc, model_version, endpoint, prediction, confidence, latency_ms.
    """
    if cancel_threshold is None:
        cancel_threshold = load_cancel_threshold()

    endpoint_counts: Counter[str] = Counter()
    model_version_counts: Counter[str] = Counter()
    eta_values: list[float] = []
    cancel_probs: list[float] = []
    latencies_ms: list[float] = []
    missing_field_records = 0

    for record in records:
        endpoint = record.get("endpoint")
        if not isinstance(endpoint, str) or not endpoint.strip():
            endpoint_counts["<missing>"] += 1
            missing_field_records += 1
        else:
            endpoint_counts[endpoint] += 1

        version = record.get("model_version")
        if isinstance(version, str) and version.strip():
            model_version_counts[version] += 1

        pred_val = _to_finite_float(record.get("prediction"))
        if pred_val is None:
            missing_field_records += 1
        elif endpoint in ETA_ENDPOINTS:
            eta_values.append(pred_val)
        elif endpoint in CANCEL_ENDPOINTS:
            cancel_probs.append(pred_val)

        latency_val = _to_finite_float(record.get("latency_ms"))
        if latency_val is not None and latency_val >= 0:
            latencies_ms.append(latency_val)

    high_risk_count = sum(1 for p in cancel_probs if p >= cancel_threshold)

    eta_summary = {
        "count": len(eta_values),
        "mean_min": round(float(np.mean(eta_values)), 4) if eta_values else None,
        "min_min": round(float(np.min(eta_values)), 4) if eta_values else None,
        "max_min": round(float(np.max(eta_values)), 4) if eta_values else None,
        "std_min": round(float(np.std(eta_values)), 4) if eta_values else None,
    }

    cancel_summary = {
        "count": len(cancel_probs),
        "threshold": float(cancel_threshold),
        "mean_probability": (
            round(float(np.mean(cancel_probs)), 4) if cancel_probs else None
        ),
        "max_probability": (
            round(float(np.max(cancel_probs)), 4) if cancel_probs else None
        ),
        "flagged_count": high_risk_count,
        "flagged_rate": (
            round(high_risk_count / len(cancel_probs), 4)
            if cancel_probs
            else None
        ),
    }

    latency_summary = {
        "count": len(latencies_ms),
        "mean_ms": round(float(np.mean(latencies_ms)), 3) if latencies_ms else None,
        "p50_ms": (
            round(float(np.percentile(latencies_ms, 50)), 3)
            if latencies_ms
            else None
        ),
        "p95_ms": (
            round(float(np.percentile(latencies_ms, 95)), 3)
            if latencies_ms
            else None
        ),
        "p99_ms": (
            round(float(np.percentile(latencies_ms, 99)), 3)
            if latencies_ms
            else None
        ),
    }

    return {
        "total_valid_records": len(records),
        "malformed_lines": malformed_lines,
        "missing_or_invalid_field_records": missing_field_records,
        "endpoints": dict(sorted(endpoint_counts.items())),
        "model_versions": dict(sorted(model_version_counts.items())),
        "eta": eta_summary,
        "cancellation": cancel_summary,
        "latency_ms": latency_summary,
    }


def generate_summary(
    records: list[dict[str, Any]],
    *,
    malformed_lines: int = 0,
    cancel_threshold: float | None = None,
) -> dict[str, Any]:
    """Print a privacy-safe operational summary of prediction logs."""
    summary = summarize_predictions(
        records,
        malformed_lines=malformed_lines,
        cancel_threshold=cancel_threshold,
    )

    if summary["total_valid_records"] == 0:
        print("No valid prediction records available.")
        if malformed_lines:
            print(f"Malformed lines skipped: {malformed_lines}")
        return summary

    print("\n" + "=" * 58)
    print("   ZOMATO ORDER INTELLIGENCE — PRIVACY-SAFE LOG SUMMARY")
    print("=" * 58)

    print("\n1. API PREDICTION VOLUME (BY ENDPOINT)")
    print("-" * 40)
    print(f"Valid JSONL records: {summary['total_valid_records']}")
    for endpoint, count in summary["endpoints"].items():
        print(f"  {endpoint}: {count}")

    print("\n2. ETA MODEL MONITORING (/predict/eta)")
    print("-" * 40)
    eta = summary["eta"]
    if eta["count"] > 0:
        print(f"ETA predictions: {eta['count']}")
        print(f"Average predicted ETA: {eta['mean_min']:.2f} minutes")
        print(f"Min / Max ETA: {eta['min_min']:.2f} / {eta['max_min']:.2f} minutes")
        print(f"ETA std dev: {eta['std_min']:.2f} minutes")
    else:
        print("No ETA predictions available.")

    print("\n3. CANCELLATION MODEL MONITORING (/predict/cancel-risk & /cancellation)")
    print("-" * 40)
    cancel = summary["cancellation"]
    if cancel["count"] > 0:
        print(f"Cancellation predictions: {cancel['count']}")
        print(f"Average cancellation probability: {cancel['mean_probability']:.4f}")
        print(f"Maximum cancellation probability: {cancel['max_probability']:.4f}")
        print(
            f"Flagged (>= {cancel['threshold']:.2f}): "
            f"{cancel['flagged_count']} ({cancel['flagged_rate'] * 100:.2f}%)"
        )
    else:
        print("No cancellation predictions available.")

    print("\n4. LATENCY & LOG HYGIENE")
    print("-" * 40)
    lat = summary["latency_ms"]
    if lat["count"] > 0:
        print(
            f"Latency (n={lat['count']}): mean={lat['mean_ms']:.3f} ms | "
            f"P50={lat['p50_ms']:.3f} ms | P95={lat['p95_ms']:.3f} ms | P99={lat['p99_ms']:.3f} ms"
        )
    else:
        print("No latency observations available.")
    print(f"Malformed lines skipped: {summary['malformed_lines']}")
    print(f"Records missing endpoint/prediction: {summary['missing_or_invalid_field_records']}")
    print("\n" + "=" * 58)
    return summary


if __name__ == "__main__":
    loaded_records, bad_lines = load_predictions()
    generate_summary(loaded_records, malformed_lines=bad_lines)
