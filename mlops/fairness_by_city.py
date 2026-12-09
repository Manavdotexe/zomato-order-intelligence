
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "test.csv")

eta_model = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
cancel_model = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")

with open(ROOT / "models" / "cancel_threshold.json", encoding="utf-8") as f:
    threshold = json.load(f)["threshold"]

# Generate predictions using the saved pipelines.
X_eta = df[list(eta_model.feature_names_in_)]
X_cancel = df[list(cancel_model.feature_names_in_)]

eta_predictions = eta_model.predict(X_eta)
cancel_probabilities = cancel_model.predict_proba(X_cancel)[:, 1]
cancel_predictions = (cancel_probabilities >= threshold).astype(int)

results = df[["city", "delivery_time_min", "cancelled"]].copy()

results["eta_prediction"] = eta_predictions
results["cancel_probability"] = cancel_probabilities
results["cancel_prediction"] = cancel_predictions

rows = []

for city, group in results.groupby("city"):
    actual = group["cancelled"].astype(int).to_numpy()
    predicted = group["cancel_prediction"].to_numpy()

    tp = int(((actual == 1) & (predicted == 1)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())

    n = len(group)

    selection_rate = predicted.mean()
    tpr = tp / (tp + fn) if (tp + fn) else np.nan
    fpr = fp / (fp + tn) if (fp + tn) else np.nan
    precision = tp / (tp + fp) if (tp + fp) else 0.0

    actual_eta = group["delivery_time_min"].to_numpy()
    predicted_eta = group["eta_prediction"].to_numpy()

    eta_mae = np.mean(np.abs(actual_eta - predicted_eta))
    eta_rmse = np.sqrt(np.mean((actual_eta - predicted_eta) ** 2))

    pr_auc = (
        average_precision_score(actual, group["cancel_probability"])
        if len(np.unique(actual)) == 2
        else np.nan
    )

    cost_per_1000 = ((fn * 120 + fp * 15) / n) * 1000

    rows.append({
        "city": city,
        "orders": n,
        "actual_cancellations": int(actual.sum()),
        "predicted_flags": int(predicted.sum()),
        "selection_rate": selection_rate,
        "true_positive_rate": tpr,
        "false_positive_rate": fpr,
        "precision": precision,
        "f1": (
            2 * precision * tpr / (precision + tpr)
            if precision + tpr > 0 else 0.0
        ),
        "pr_auc": pr_auc,
        "eta_mae_min": eta_mae,
        "eta_rmse_min": eta_rmse,
        "false_positives": fp,
        "false_negatives": fn,
        "cost_per_1000_inr": cost_per_1000,
    })

metrics = pd.DataFrame(rows).sort_values("city")

# Required aggregate fairness measures.
selection_rates = metrics["selection_rate"]
tprs = metrics["true_positive_rate"]

demographic_parity_difference = (
    selection_rates.max() - selection_rates.min()
)

equal_opportunity_difference = (
    tprs.max() - tprs.min()
)

selection_ratio = (
    selection_rates.min() / selection_rates.max()
    if selection_rates.max() > 0 else np.nan
)

selection_ratio_flag = (
    "FLAGGED (< 0.80)"
    if selection_ratio < 0.80
    else "Not flagged (>= 0.80)"
)

output_path = ROOT / "reports" / "city_fairness_metrics.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)
metrics.to_csv(output_path, index=False)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 240)

print("\nCITY-WISE FAIRNESS AND MODEL PERFORMANCE")
print("=" * 120)
print(metrics.round(4).to_string(index=False))

print("\nAGGREGATE FAIRNESS MEASURES")
print("=" * 70)
print(f"Cancellation threshold: {threshold}")
print(f"Demographic parity difference: {demographic_parity_difference:.4f}")
print(f"Equal opportunity difference: {equal_opportunity_difference:.4f}")
print(f"Selection ratio: {selection_ratio:.4f}")
print(f"Selection ratio assessment: {selection_ratio_flag}")

print("\nINTERPRETATION")
print("=" * 70)
print(
    "Demographic parity difference measures the largest gap in "
    "cancellation-flag selection rates across cities."
)
print(
    "Equal opportunity difference measures the largest gap in "
    "true-positive rates across cities."
)
print(
    "Selection ratio compares the lowest city selection rate "
    "with the highest city selection rate."
)

print(f"\nSaved: {output_path}")
