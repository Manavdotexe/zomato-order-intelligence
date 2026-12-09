
from pathlib import Path
import json

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# PROJECT PATHS AND CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
LOG_PATH = PROJECT_ROOT / "logs" / "predictions.jsonl"

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "promo_used",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
]

MIN_SAMPLE_SIZE = 100
PSI_EPSILON = 1e-6


# ---------------------------------------------------------
# LOAD TRAINING BASELINE
# ---------------------------------------------------------

def load_training_data():

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Training data not found: {TRAIN_PATH}")

    return pd.read_csv(TRAIN_PATH)


# ---------------------------------------------------------
# LOAD AND DEDUPLICATE API INPUTS
# ---------------------------------------------------------

def load_prediction_inputs():

    if not LOG_PATH.exists():
        raise FileNotFoundError(f"Prediction log not found: {LOG_PATH}")

    unique_inputs = {}

    with open(LOG_PATH, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)
                features = record.get("input_features")

                if not features:
                    continue

                # ETA and cancellation logs for the same order
                # should count as one input observation.
                signature = json.dumps(
                    features,
                    sort_keys=True,
                    default=str,
                )

                unique_inputs[signature] = features

            except (json.JSONDecodeError, TypeError):
                print(f"Warning: Invalid record at line {line_number}")

    if not unique_inputs:
        raise ValueError("No valid prediction inputs found.")

    return pd.DataFrame(list(unique_inputs.values()))


# ---------------------------------------------------------
# POPULATION STABILITY INDEX
# ---------------------------------------------------------

def calculate_psi(reference, current):

    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    reference = np.nan_to_num(reference, nan=0.0)
    current = np.nan_to_num(current, nan=0.0)

    reference = np.clip(reference, PSI_EPSILON, None)
    current = np.clip(current, PSI_EPSILON, None)

    return float(
        np.sum(
            (current - reference)
            * np.log(current / reference)
        )
    )


# ---------------------------------------------------------
# NUMERIC FEATURE DRIFT
# ---------------------------------------------------------

def numeric_drift(reference, current):

    reference = pd.to_numeric(
        reference, errors="coerce"
    ).dropna().to_numpy()

    current = pd.to_numeric(
        current, errors="coerce"
    ).dropna().to_numpy()

    if len(reference) == 0 or len(current) == 0:
        return None

    # Create decile bins using training data only.
    quantiles = np.quantile(
        reference,
        np.linspace(0, 1, 11),
    )

    edges = np.unique(quantiles)

    if len(edges) < 2:
        return None

    edges[0] = -np.inf
    edges[-1] = np.inf

    reference_counts, _ = np.histogram(reference, bins=edges)
    current_counts, _ = np.histogram(current, bins=edges)

    reference_dist = reference_counts / len(reference)
    current_dist = current_counts / len(current)

    return calculate_psi(reference_dist, current_dist)


# ---------------------------------------------------------
# CATEGORICAL FEATURE DRIFT
# ---------------------------------------------------------

def categorical_drift(reference, current):

    reference = reference.fillna("__MISSING__").astype(str)
    current = current.fillna("__MISSING__").astype(str)

    if len(reference) == 0 or len(current) == 0:
        return None

    # Include unseen categories as OTHER.
    categories = sorted(set(reference.unique()))
    categories.append("__OTHER__")

    reference_mapped = reference.where(
        reference.isin(categories[:-1]), "__OTHER__"
    )

    current_mapped = current.where(
        current.isin(categories[:-1]), "__OTHER__"
    )

    reference_dist = (
        reference_mapped.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
        .to_numpy()
    )

    current_dist = (
        current_mapped.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
        .to_numpy()
    )

    return calculate_psi(reference_dist, current_dist)


# ---------------------------------------------------------
# DRIFT REPORT
# ---------------------------------------------------------

def drift_status(psi, sample_size):

    if sample_size < MIN_SAMPLE_SIZE:
        return "INSUFFICIENT_DATA"

    if psi is None:
        return "NOT_COMPUTED"

    if psi < 0.10:
        return "STABLE"

    if psi < 0.20:
        return "MODERATE_DRIFT"

    return "SIGNIFICANT_DRIFT"


def run_drift_detection():

    training = load_training_data()
    current = load_prediction_inputs()

    print("\n" + "=" * 65)
    print("          ZOMATO ORDER INTELLIGENCE - DATA DRIFT")
    print("=" * 65)

    print(f"\nTraining baseline rows: {len(training)}")
    print(f"Unique incoming requests: {len(current)}")

    print("\nNUMERIC FEATURE DRIFT")
    print("-" * 65)

    for feature in NUMERIC_FEATURES:

        psi = numeric_drift(
            training[feature],
            current[feature],
        )

        valid_count = pd.to_numeric(
            current[feature], errors="coerce"
        ).notna().sum()

        status = drift_status(psi, len(current))

        psi_text = f"{psi:.4f}" if psi is not None else "N/A"

        print(
            f"{feature:<22} PSI: {psi_text:<10} "
            f"Status: {status}"
        )

    print("\nCATEGORICAL FEATURE DRIFT")
    print("-" * 65)

    for feature in CATEGORICAL_FEATURES:

        psi = categorical_drift(
            training[feature],
            current[feature],
        )

        status = drift_status(psi, len(current))

        psi_text = f"{psi:.4f}" if psi is not None else "N/A"

        print(
            f"{feature:<22} PSI: {psi_text:<10} "
            f"Status: {status}"
        )

    print("\nPSI INTERPRETATION")
    print("-" * 65)
    print("PSI < 0.10       : Stable")
    print("0.10 to < 0.20   : Moderate drift")
    print("PSI >= 0.20      : Significant drift")
    print(f"Minimum sample   : {MIN_SAMPLE_SIZE} unique requests")

    if len(current) < MIN_SAMPLE_SIZE:
        print(
            "\nWARNING: Insufficient incoming data. "
            "PSI values are exploratory, not reliable drift alerts."
        )

    print("\n" + "=" * 65)


if __name__ == "__main__":
    run_drift_detection()
