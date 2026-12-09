
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

TEST_PATH = ROOT / "data" / "test.csv"
ETA_MODEL_PATH = ROOT / "models" / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"

OUTPUT_PATH = ROOT / "reports" / "city_fairness_confidence_intervals.csv"

N_BOOTSTRAPS = 2000
RANDOM_SEED = 42
CONFIDENCE_LEVEL = 0.95

# Load data and saved models
df = pd.read_csv(TEST_PATH)

eta_model = joblib.load(ETA_MODEL_PATH)
cancel_model = joblib.load(CANCEL_MODEL_PATH)

with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
    threshold = json.load(f)["threshold"]

# Prepare model inputs using the saved pipeline schemas
X_eta = df[list(eta_model.feature_names_in_)]
X_cancel = df[list(cancel_model.feature_names_in_)]

# Generate predictions once; bootstrap the evaluation observations
eta_predictions = eta_model.predict(X_eta)
cancel_probabilities = cancel_model.predict_proba(X_cancel)[:, 1]
cancel_predictions = (cancel_probabilities >= threshold).astype(int)

results = df[["city", "delivery_time_min", "cancelled"]].copy()
results["eta_prediction"] = eta_predictions
results["cancel_probability"] = cancel_probabilities
results["cancel_prediction"] = cancel_predictions

rng = np.random.default_rng(RANDOM_SEED)

alpha = 1 - CONFIDENCE_LEVEL
lower_percentile = 100 * alpha / 2
upper_percentile = 100 * (1 - alpha / 2)


def calculate_metrics(group):
    """Calculate metrics for one sample of orders."""

    actual_eta = group["delivery_time_min"].to_numpy()
    predicted_eta = group["eta_prediction"].to_numpy()

    actual_cancel = group["cancelled"].to_numpy(dtype=int)
    predicted_cancel = group["cancel_prediction"].to_numpy(dtype=int)

    eta_mae = np.mean(np.abs(actual_eta - predicted_eta))

    true_positives = np.sum(
        (actual_cancel == 1) & (predicted_cancel == 1)
    )
    false_positives = np.sum(
        (actual_cancel == 0) & (predicted_cancel == 1)
    )
    false_negatives = np.sum(
        (actual_cancel == 1) & (predicted_cancel == 0)
    )

    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives

    precision = (
        true_positives / precision_denominator
        if precision_denominator > 0 else np.nan
    )

    recall = (
        true_positives / recall_denominator
        if recall_denominator > 0 else np.nan
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if np.isfinite(precision)
        and np.isfinite(recall)
        and (precision + recall) > 0
        else 0.0
    )

    return {
        "eta_mae_min": eta_mae,
        "cancellation_precision": precision,
        "cancellation_recall": recall,
        "cancellation_f1": f1,
    }


def confidence_interval(values):
    """Return percentile-based 95% bootstrap confidence interval."""

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan, np.nan

    lower, upper = np.percentile(
        values,
        [lower_percentile, upper_percentile]
    )

    return lower, upper


rows = []

for city, city_group in results.groupby("city"):

    city_group = city_group.reset_index(drop=True)
    n = len(city_group)

    # Point estimates from the original city test sample
    point_estimates = calculate_metrics(city_group)

    bootstrap_values = {
        metric: []
        for metric in point_estimates
    }

    # Resample orders with replacement within this city
    for _ in range(N_BOOTSTRAPS):
        indices = rng.integers(0, n, size=n)
        bootstrap_sample = city_group.iloc[indices]

        sample_metrics = calculate_metrics(bootstrap_sample)

        for metric, value in sample_metrics.items():
            bootstrap_values[metric].append(value)

    row = {
        "city": city,
        "orders": n,
        "actual_cancellations": int(city_group["cancelled"].sum()),
        "predicted_cancellations": int(
            city_group["cancel_prediction"].sum()
        ),
    }

    for metric, estimate in point_estimates.items():
        lower, upper = confidence_interval(
            bootstrap_values[metric]
        )

        row[f"{metric}_estimate"] = estimate
        row[f"{metric}_ci_lower"] = lower
        row[f"{metric}_ci_upper"] = upper

    rows.append(row)

metrics = pd.DataFrame(rows).sort_values("city")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
metrics.to_csv(OUTPUT_PATH, index=False)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 250)

print("\nCITY-WISE 95% BOOTSTRAP CONFIDENCE INTERVALS")
print("=" * 130)

for _, row in metrics.iterrows():
    print(f"\n{row['city']} | Orders: {row['orders']}")
    print(
        f"  ETA MAE: {row['eta_mae_min_estimate']:.3f} min "
        f"[{row['eta_mae_min_ci_lower']:.3f}, "
        f"{row['eta_mae_min_ci_upper']:.3f}]"
    )
    print(
        f"  Cancellation precision: "
        f"{row['cancellation_precision_estimate']:.3f} "
        f"[{row['cancellation_precision_ci_lower']:.3f}, "
        f"{row['cancellation_precision_ci_upper']:.3f}]"
    )
    print(
        f"  Cancellation recall: "
        f"{row['cancellation_recall_estimate']:.3f} "
        f"[{row['cancellation_recall_ci_lower']:.3f}, "
        f"{row['cancellation_recall_ci_upper']:.3f}]"
    )
    print(
        f"  Cancellation F1: "
        f"{row['cancellation_f1_estimate']:.3f} "
        f"[{row['cancellation_f1_ci_lower']:.3f}, "
        f"{row['cancellation_f1_ci_upper']:.3f}]"
    )

print("\nBootstrap settings:")
print(f"  Resamples per city: {N_BOOTSTRAPS}")
print(f"  Confidence level: {CONFIDENCE_LEVEL:.0%}")
print(f"  Random seed: {RANDOM_SEED}")
print(f"  Cancellation threshold: {threshold}")

print(f"\nSaved report: {OUTPUT_PATH}")
