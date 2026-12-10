
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score, mean_squared_error


ROOT = Path(__file__).resolve().parents[1]

# Ensure the project root is available for imports.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXPECTED_FEATURE_COUNTS = {
    "ETA": 29,
    "CANCELLATION": 34,
}

MIN_CANCEL_SHARE = 0.05
MIN_ETA_IMPROVEMENT = 0.30

results = []


def to_dense_array(values):
    """Convert dense or sparse transformed features to a NumPy array."""
    if sparse.issparse(values):
        values = values.toarray()
    return np.asarray(values, dtype=float)


def record(category, name, passed, detail=""):
    results.append((category, name, bool(passed)))

    status = "PASS" if passed else "FAIL"
    suffix = f" — {detail}" if detail else ""

    print(f"[{status}] {category}: {name}{suffix}")


def load_inputs():
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")

    eta = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    cancel = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")

    with open(
        ROOT / "models" / "cancel_threshold.json",
        encoding="utf-8",
    ) as file:
        threshold_config = json.load(file)

    return train, test, eta, cancel, threshold_config


def check_binary_target(data, dataset_name):
    target = data["cancelled"]

    valid = (
        target.notna().all()
        and set(target.unique()).issubset({0, 1})
        and set(target.unique()) == {0, 1}
    )

    record(
        "DATA QUALITY",
        f"{dataset_name} cancellation target is binary",
        valid,
        f"values={sorted(target.dropna().unique().tolist())}",
    )

    return valid


def check_feature_pipeline(name, pipeline, train, test):
    expected = EXPECTED_FEATURE_COUNTS[name]

    train_features = to_dense_array(
        pipeline[:-1].transform(train)
    )
    test_features = to_dense_array(
        pipeline[:-1].transform(test)
    )

    record(
        "DATA QUALITY",
        f"{name} expected feature count",
        train_features.shape[1] == expected
        and test_features.shape[1] == expected,
        (
            f"train={train_features.shape[1]}, "
            f"test={test_features.shape[1]}, expected={expected}"
        ),
    )

    missing_count = int(
        np.isnan(train_features).sum()
        + np.isnan(test_features).sum()
    )

    record(
        "DATA QUALITY",
        f"{name} imputation / missing-value check",
        missing_count == 0,
        f"missing values={missing_count}",
    )

    finite = (
        np.isfinite(train_features).all()
        and np.isfinite(test_features).all()
    )

    record(
        "DATA QUALITY",
        f"{name} transformed values are finite",
        finite,
    )

    constant_count = int(
        np.sum(np.var(train_features, axis=0) == 0)
    )

    record(
        "DATA QUALITY",
        f"{name} has no constant features",
        constant_count == 0,
        f"constant features={constant_count}",
    )

    return train_features, test_features


def run_release_gates(simulate_failure=False):
    train, test, eta, cancel, threshold_config = load_inputs()

    print("\n========== DATA QUALITY GATES ==========")

    check_binary_target(train, "Training")
    check_binary_target(test, "Test")

    counts = train["cancelled"].value_counts()
    minority_share = float(counts.min() / counts.sum())

    record(
        "DATA QUALITY",
        "Cancellation minority share >= 5%",
        minority_share >= MIN_CANCEL_SHARE,
        f"minority share={minority_share:.4%}",
    )

    check_feature_pipeline("ETA", eta, train, test)
    check_feature_pipeline("CANCELLATION", cancel, train, test)

    print("\n========== MODEL QUALITY GATES ==========")

    # ETA model versus a training-mean baseline.
    y_eta_train = train["delivery_time_min"]
    y_eta_test = test["delivery_time_min"]

    eta_predictions = np.asarray(eta.predict(test), dtype=float)

    baseline_predictions = np.full(
        len(test),
        y_eta_train.mean(),
    )

    eta_rmse = float(
        np.sqrt(mean_squared_error(y_eta_test, eta_predictions))
    )

    baseline_rmse = float(
        np.sqrt(mean_squared_error(y_eta_test, baseline_predictions))
    )

    eta_improvement = 1 - eta_rmse / baseline_rmse

    record(
        "MODEL QUALITY",
        "ETA RMSE is at least 30% below baseline",
        eta_improvement >= MIN_ETA_IMPROVEMENT,
        (
            f"model RMSE={eta_rmse:.4f}, "
            f"baseline RMSE={baseline_rmse:.4f}, "
            f"improvement={eta_improvement:.2%}"
        ),
    )

    # Cancellation model.
    y_cancel_test = test["cancelled"].astype(int)

    cancel_probabilities = cancel.predict_proba(test)[:, 1]

    positive_rate = float(y_cancel_test.mean())
    pr_auc = float(
        average_precision_score(
            y_cancel_test,
            cancel_probabilities,
        )
    )

    record(
        "MODEL QUALITY",
        "Cancellation PR-AUC >= 2x positive rate",
        pr_auc >= 2 * positive_rate,
        (
            f"PR-AUC={pr_auc:.4f}, "
            f"required={2 * positive_rate:.4f}"
        ),
    )

    record(
        "MODEL QUALITY",
        "Cancellation probabilities contain no NaN or infinity",
        np.isfinite(cancel_probabilities).all(),
    )

    print("\n========== OUTPUT QUALITY GATES ==========")

    threshold = float(threshold_config["threshold"])

    cancel_predictions = (
        cancel_probabilities >= threshold
    ).astype(int)

    # Failure injection affects only this in-memory prediction array.
    if simulate_failure:
        print(
            "\n[DEMONSTRATION] Injecting one invalid ETA prediction "
            "(zero minutes). Saved model and data are unchanged."
        )
        eta_predictions = eta_predictions.copy()
        eta_predictions[0] = 0.0

    record(
        "OUTPUT QUALITY",
        "Cancellation predictions are binary (0 or 1)",
        set(np.unique(cancel_predictions)).issubset({0, 1}),
        f"values={sorted(np.unique(cancel_predictions).tolist())}",
    )

    record(
        "OUTPUT QUALITY",
        "All ETA predictions are positive",
        np.isfinite(eta_predictions).all()
        and np.all(eta_predictions > 0),
        f"minimum ETA prediction={np.min(eta_predictions):.4f}",
    )

    print("\n========== RELEASE GATE SUMMARY ==========")

    categories = [
        "DATA QUALITY",
        "MODEL QUALITY",
        "OUTPUT QUALITY",
    ]

    all_passed = True

    for category in categories:
        category_results = [
            passed
            for result_category, _, passed in results
            if result_category == category
        ]

        category_passed = (
            bool(category_results)
            and all(category_results)
        )

        print(
            f"{category}: "
            f"{'PASS' if category_passed else 'FAIL'}"
        )

        all_passed = all_passed and category_passed

    print(
        "\nFINAL RELEASE STATUS:",
        "PASS" if all_passed else "FAIL",
    )

    return 0 if all_passed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Zomato Order Intelligence release gates"
    )

    parser.add_argument(
        "--simulate-failure",
        action="store_true",
        help="Inject an invalid ETA output to demonstrate a failing gate.",
    )

    args = parser.parse_args()

    sys.exit(
        run_release_gates(
            simulate_failure=args.simulate_failure
        )
    )
