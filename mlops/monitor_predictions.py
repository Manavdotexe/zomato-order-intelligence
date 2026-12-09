
from pathlib import Path
import json
from collections import Counter

import numpy as np


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

LOG_PATH = PROJECT_ROOT / "logs" / "predictions.jsonl"


# ---------------------------------------------------------
# LOAD PREDICTION LOGS
# ---------------------------------------------------------

def load_predictions():

    if not LOG_PATH.exists():
        raise FileNotFoundError(
            f"Prediction log not found: {LOG_PATH}"
        )

    records = []

    with open(LOG_PATH, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"Warning: Invalid JSON at line {line_number}")

    return records


# ---------------------------------------------------------
# GENERATE MONITORING SUMMARY
# ---------------------------------------------------------

def generate_summary(records):

    if not records:
        print("No prediction records available.")
        return

    prediction_counts = Counter(
        record.get("prediction_type", "unknown")
        for record in records
    )

    eta_values = []
    cancellation_probabilities = []
    high_risk_count = 0

    for record in records:

        result = record.get("prediction_result", {})

        if record.get("prediction_type") == "eta":
            value = result.get("predicted_delivery_time_min")

            if value is not None:
                eta_values.append(float(value))

        elif record.get("prediction_type") == "cancellation":
            probability = result.get("cancellation_probability")

            if probability is not None:
                cancellation_probabilities.append(float(probability))

            if result.get("predicted_cancelled") is True:
                high_risk_count += 1

    print("\n" + "=" * 55)
    print("       ZOMATO ORDER INTELLIGENCE MONITORING")
    print("=" * 55)

    print("\n1. API PREDICTION VOLUME")
    print("-" * 35)
    print(f"Total predictions: {len(records)}")

    for prediction_type, count in sorted(prediction_counts.items()):
        print(f"{prediction_type}: {count}")

    print("\n2. ETA MODEL MONITORING")
    print("-" * 35)

    if eta_values:
        print(f"ETA predictions: {len(eta_values)}")
        print(f"Average predicted ETA: {np.mean(eta_values):.2f} minutes")
        print(f"Minimum predicted ETA: {np.min(eta_values):.2f} minutes")
        print(f"Maximum predicted ETA: {np.max(eta_values):.2f} minutes")
        print(f"ETA standard deviation: {np.std(eta_values):.2f}")
    else:
        print("No ETA predictions available.")

    print("\n3. CANCELLATION MODEL MONITORING")
    print("-" * 35)

    if cancellation_probabilities:

        print(
            f"Cancellation predictions: "
            f"{len(cancellation_probabilities)}"
        )

        print(
            f"Average cancellation probability: "
            f"{np.mean(cancellation_probabilities):.4f}"
        )

        print(
            f"Maximum cancellation probability: "
            f"{np.max(cancellation_probabilities):.4f}"
        )

        print(
            f"High-risk predictions: {high_risk_count}"
        )

        print(
            f"High-risk prediction rate: "
            f"{high_risk_count / len(cancellation_probabilities) * 100:.2f}%"
        )

    else:
        print("No cancellation predictions available.")

    print("\n4. DATA QUALITY")
    print("-" * 35)

    unique_ids = {
        record.get("prediction_id")
        for record in records
        if record.get("prediction_id")
    }

    print(f"Unique prediction IDs: {len(unique_ids)}")
    print(f"Duplicate or missing IDs: {len(records) - len(unique_ids)}")

    print("\n" + "=" * 55)


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

if __name__ == "__main__":

    predictions = load_predictions()
    generate_summary(predictions)
