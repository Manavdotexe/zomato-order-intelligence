
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
)
from scipy.stats import zscore


# --------------------------------------------------
# Configuration
# --------------------------------------------------

RANDOM_STATE = 42

DATA_DIR = Path("data")
REPORT_DIR = Path("reports")

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
TRUTH_PATH = DATA_DIR / "anomaly_truth.csv"

ANOMALY_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]

CONTAMINATION_LEVELS = [0.005, 0.01, 0.02]


# --------------------------------------------------
# Metric calculation
# --------------------------------------------------

def score_predictions(y_true, predictions, method):
    """Calculate anomaly detection evaluation metrics."""

    return {
        "method": method,
        "flagged_count": int(np.sum(predictions)),
        "true_positives": int(
            np.sum((y_true == 1) & (predictions == 1))
        ),
        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),
    }


# --------------------------------------------------
# Load and prepare data
# --------------------------------------------------

def load_data():

    print("Loading cleaned order data...")

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    truth = pd.read_csv(TRUTH_PATH)

    # Combine Part A training and test orders.
    orders = pd.concat(
        [train, test],
        ignore_index=True,
    )

    # Validate order IDs.
    if orders["order_id"].duplicated().any():
        raise ValueError(
            "Duplicate order IDs found in cleaned data."
        )

    if "order_id" not in truth.columns:
        raise ValueError(
            "anomaly_truth.csv must contain order_id."
        )

    # Ground-truth anomaly labels.
    anomaly_ids = set(truth["order_id"])

    orders["is_anomaly"] = (
        orders["order_id"].isin(anomaly_ids).astype(int)
    )

    # Check that every ground-truth anomaly exists.
    matched_anomalies = orders["is_anomaly"].sum()

    if matched_anomalies != len(anomaly_ids):
        raise ValueError(
            "Some ground-truth anomaly IDs were not found "
            "in the cleaned orders."
        )

    print(f"Total cleaned orders: {len(orders)}")
    print(f"Ground-truth anomalies: {matched_anomalies}")

    return orders


# --------------------------------------------------
# Main anomaly detection workflow
# --------------------------------------------------

def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    orders = load_data()

    y_true = orders["is_anomaly"].to_numpy()

    # Validate required columns.
    missing_columns = [
        column
        for column in ANOMALY_FEATURES
        if column not in orders.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Impute missing numeric values using the median.
    imputer = SimpleImputer(strategy="median")

    X = pd.DataFrame(
        imputer.fit_transform(
            orders[ANOMALY_FEATURES]
        ),
        columns=ANOMALY_FEATURES,
    )

    # --------------------------------------------------
    # Method 1: Z-score
    # --------------------------------------------------

    order_values = X["order_value_inr"]

    z_scores = np.abs(
        zscore(
            order_values,
            ddof=0,
        )
    )

    z_predictions = (
        z_scores > 3
    ).astype(int)

    # --------------------------------------------------
    # Method 2: IQR
    # --------------------------------------------------

    q1 = order_values.quantile(0.25)
    q3 = order_values.quantile(0.75)

    iqr = q3 - q1

    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    iqr_predictions = (
        (order_values < lower_fence)
        | (order_values > upper_fence)
    ).astype(int)

    # --------------------------------------------------
    # Method 3: Isolation Forest
    # Base contamination = 0.01
    # --------------------------------------------------

    base_model = IsolationForest(
        n_estimators=100,
        contamination=0.01,
        random_state=RANDOM_STATE,
    )

    base_predictions = (
        base_model.fit_predict(X) == -1
    ).astype(int)

    # --------------------------------------------------
    # Compare the three methods
    # --------------------------------------------------

    results = []

    results.append(
        score_predictions(
            y_true,
            z_predictions,
            "Z-score |z| > 3",
        )
    )

    results.append(
        score_predictions(
            y_true,
            iqr_predictions,
            "IQR (1.5 x IQR)",
        )
    )

    results.append(
        score_predictions(
            y_true,
            base_predictions,
            "Isolation Forest (0.01)",
        )
    )

    results_df = pd.DataFrame(results)

    results_path = (
        REPORT_DIR / "partC_anomaly_metrics.csv"
    )

    results_df.to_csv(
        results_path,
        index=False,
    )

    print("\nANOMALY DETECTION RESULTS")

    print(
        results_df.round(4).to_string(index=False)
    )

    # --------------------------------------------------
    # IQR details
    # --------------------------------------------------

    print("\nIQR DETAILS")

    print(f"Q1: {q1:.2f}")
    print(f"Q3: {q3:.2f}")
    print(f"IQR: {iqr:.2f}")
    print(f"Lower fence: {lower_fence:.2f}")
    print(f"Upper fence: {upper_fence:.2f}")

    # --------------------------------------------------
    # Isolation Forest sensitivity analysis
    # --------------------------------------------------

    sensitivity_results = []

    for contamination in CONTAMINATION_LEVELS:

        model = IsolationForest(
            n_estimators=100,
            contamination=contamination,
            random_state=RANDOM_STATE,
        )

        predictions = (
            model.fit_predict(X) == -1
        ).astype(int)

        metrics = score_predictions(
            y_true,
            predictions,
            f"Isolation Forest ({contamination})",
        )

        sensitivity_results.append(metrics)

    sensitivity_df = pd.DataFrame(
        sensitivity_results
    )

    sensitivity_path = (
        REPORT_DIR / "partC_anomaly_sensitivity.csv"
    )

    sensitivity_df.to_csv(
        sensitivity_path,
        index=False,
    )

    print("\nISOLATION FOREST SENSITIVITY")

    print(
        sensitivity_df.round(4).to_string(index=False)
    )

    # --------------------------------------------------
    # Completion
    # --------------------------------------------------

    print("\nFILES SAVED")

    print(results_path)
    print(sensitivity_path)


if __name__ == "__main__":
    main()
