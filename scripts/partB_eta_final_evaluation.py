
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import Lasso
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline

from src.preprocessing import create_eta_preprocessing_pipeline


# -------------------------------------------------
# CONFIGURATION
# -------------------------------------------------

TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")

MODEL_PATH = Path("models/eta_pipeline.joblib")
PREDICTIONS_PATH = Path("reports/partB_eta_test_predictions.csv")
RESIDUALS_PATH = Path("reports/partB_eta_residual_analysis.csv")
EXPERIMENT_LOG_PATH = Path("experiments/experiment_log.csv")

TARGET = "delivery_time_min"

BASELINE_TEST_RMSE = 14.7496
REQUIRED_IMPROVEMENT = 0.30


# -------------------------------------------------
# HELPERS
# -------------------------------------------------

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    residuals = actual - predicted

    return {
        "n": len(actual),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
        "residual_mean": float(np.mean(residuals)),
        "residual_std": (
            float(np.std(residuals, ddof=1))
            if len(residuals) > 1 else np.nan
        ),
    }


def add_segment_result(results, segment_type, segment_name, frame):
    if frame.empty:
        return

    metrics = calculate_metrics(
        frame["actual"],
        frame["predicted"],
    )

    results.append({
        "segment_type": segment_type,
        "segment": str(segment_name),
        **metrics,
    })


# -------------------------------------------------
# MAIN
# -------------------------------------------------

def main():

    print("=" * 60)
    print("FINAL ETA MODEL EVALUATION")
    print("=" * 60)

    # -------------------------------------------------
    # 1. LOAD DATA
    # -------------------------------------------------

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]

    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET]

    print("\nDATA")
    print("Training rows:", len(train))
    print("Test rows:", len(test))

    # -------------------------------------------------
    # 2. BUILD FINAL PIPELINE
    # -------------------------------------------------

    # Frequency counts use the complete training set.
    # Test data is never used to calculate these counts.
    freq_counts = X_train["restaurant_id"].value_counts().to_dict()

    preprocessing = create_eta_preprocessing_pipeline(freq_counts)

    pipeline = Pipeline(
        steps=[
            *preprocessing.steps,
            ("model", Lasso(alpha=0.01, max_iter=100000)),
        ]
    )

    # -------------------------------------------------
    # 3. FIT ON COMPLETE TRAINING SET
    # -------------------------------------------------

    print("\nTraining final Lasso pipeline on complete training set...")

    pipeline.fit(X_train, y_train)

    print("Training completed.")

    # -------------------------------------------------
    # 4. SAVE FINAL MODEL
    # -------------------------------------------------

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, MODEL_PATH)

    model_size_bytes = MODEL_PATH.stat().st_size
    model_size_mb = model_size_bytes / (1024 * 1024)
    model_hash = sha256_file(MODEL_PATH)

    print("\nMODEL ARTIFACT")
    print("Path:", MODEL_PATH)
    print(f"Size: {model_size_mb:.4f} MB")
    print("SHA256:", model_hash)

    if model_size_mb >= 25:
        raise ValueError("Model exceeds the 25 MB size limit.")

    # -------------------------------------------------
    # 5. FINAL TEST PREDICTION
    # -------------------------------------------------

    print("\nGenerating final test predictions...")

    predictions = pipeline.predict(X_test)

    # Store the predictions once and reuse them for all
    # subsequent metrics and residual analyses.
    residuals = y_test.to_numpy() - predictions

    prediction_df = pd.DataFrame({
        "order_id": (
            test["order_id"].values
            if "order_id" in test.columns
            else np.arange(len(test))
        ),
        "city": (
            test["city"].values
            if "city" in test.columns
            else "unknown"
        ),
        "distance_km": (
            test["distance_km"].values
            if "distance_km" in test.columns
            else np.nan
        ),
        "actual": y_test.to_numpy(),
        "predicted": predictions,
        "residual": residuals,
        "absolute_error": np.abs(residuals),
    })

    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    prediction_df.to_csv(PREDICTIONS_PATH, index=False)

    # -------------------------------------------------
    # 6. OVERALL TEST METRICS
    # -------------------------------------------------

    overall = calculate_metrics(
        prediction_df["actual"],
        prediction_df["predicted"],
    )

    test_r2 = float(
        r2_score(
            prediction_df["actual"],
            prediction_df["predicted"],
        )
    )

    improvement = (
        (BASELINE_TEST_RMSE - overall["rmse"])
        / BASELINE_TEST_RMSE
    ) * 100

    maximum_allowed_rmse = (
        BASELINE_TEST_RMSE * (1 - REQUIRED_IMPROVEMENT)
    )

    print("\nFINAL TEST RESULTS")
    print("-" * 40)
    print(f"Test RMSE: {overall['rmse']:.4f} minutes")
    print(f"Test MAE:  {overall['mae']:.4f} minutes")
    print(f"Test R2:   {test_r2:.4f}")
    print(f"Residual mean: {overall['residual_mean']:.4f}")
    print(f"Residual std:  {overall['residual_std']:.4f}")

    print(f"\nBaseline RMSE: {BASELINE_TEST_RMSE:.4f}")
    print(f"Required RMSE: <= {maximum_allowed_rmse:.4f}")
    print(f"Improvement over baseline: {improvement:.2f}%")

    print(
        "30% improvement target:",
        "PASSED" if overall["rmse"] <= maximum_allowed_rmse else "NOT PASSED",
    )

    # -------------------------------------------------
    # 7. RESIDUAL ANALYSIS BY CITY
    # -------------------------------------------------

    segment_results = []

    for city, group in prediction_df.groupby("city", dropna=False):
        add_segment_result(
            segment_results,
            "city",
            city,
            group,
        )

    # -------------------------------------------------
    # 8. RESIDUAL ANALYSIS BY DISTANCE BAND
    # -------------------------------------------------

    prediction_df["distance_band"] = pd.cut(
        prediction_df["distance_km"],
        bins=[-np.inf, 3, 7, np.inf],
        labels=["short", "medium", "long"],
        right=True,
    )

    # Short: distance <= 3 km
    # Medium: 3 km < distance <= 7 km
    # Long: distance > 7 km

    for band in ["short", "medium", "long"]:
        group = prediction_df[
            prediction_df["distance_band"] == band
        ]

        add_segment_result(
            segment_results,
            "distance_band",
            band,
            group,
        )

    # -------------------------------------------------
    # 9. MISSING-DISTANCE ANALYSIS
    # -------------------------------------------------

    missing_distance = prediction_df[
        prediction_df["distance_km"].isna()
    ]

    add_segment_result(
        segment_results,
        "distance_quality",
        "missing_distance",
        missing_distance,
    )

    print("\nMISSING DISTANCE ORDERS")
    print("Count:", len(missing_distance))

    # -------------------------------------------------
    # 10. SAVE RESIDUAL REPORT
    # -------------------------------------------------

    residual_report = pd.DataFrame(segment_results)

    RESIDUALS_PATH.parent.mkdir(parents=True, exist_ok=True)
    residual_report.to_csv(RESIDUALS_PATH, index=False)

    print("\nRESIDUAL ANALYSIS")
    print("-" * 60)
    print(residual_report.to_string(index=False))

    # -------------------------------------------------
    # 11. DISTANCE ERROR TREND
    # -------------------------------------------------

    distance_results = residual_report[
        residual_report["segment_type"] == "distance_band"
    ]

    if len(distance_results) >= 2:

        distance_results = distance_results.copy()

        distance_results["segment"] = pd.Categorical(
            distance_results["segment"],
            categories=["short", "medium", "long"],
            ordered=True,
        )

        distance_results = distance_results.sort_values("segment")

        print("\nDISTANCE ERROR TREND")
        for _, row in distance_results.iterrows():
            print(
                f"{row['segment']}: "
                f"RMSE={row['rmse']:.4f}, "
                f"Residual std={row['residual_std']:.4f}, "
                f"n={row['n']}"
            )

    # -------------------------------------------------
    # 12. UPDATE EXPERIMENT LOG WITH ONE FINAL ROW
    # -------------------------------------------------

    if not EXPERIMENT_LOG_PATH.exists():
        raise FileNotFoundError(
            "Experiment log not found. Build it before final evaluation."
        )

    experiment_log = pd.read_csv(EXPERIMENT_LOG_PATH)

    if "FINAL" in experiment_log["run_id"].astype(str).values:
        raise ValueError(
            "A FINAL experiment row already exists. "
            "Refusing to add another."
        )

    data_version = sha256_file(TRAIN_PATH)

    if experiment_log["data_version"].nunique() != 1:
        raise ValueError("Experiment log contains inconsistent data hashes.")

    if experiment_log["data_version"].iloc[0] != data_version:
        raise ValueError(
            "Training data hash differs from the experiment log. "
            "Rebuild the experiment log before continuing."
        )

    final_row = {
        "run_id": "FINAL",
        "model": "Lasso",
        "data_version": data_version,
        "params_json": json.dumps({
            "alpha": 0.01,
            "max_iter": 100000,
        }, sort_keys=True),
        "cv_rmse_mean": 5.9918,
        "cv_rmse_std": 0.1544,
        "val_rmse": 6.0153,
        "test_rmse": overall["rmse"],
        "test_mae": overall["mae"],
        "test_r2": test_r2,
        "notes": (
            "Final Lasso pipeline fitted on complete training set. "
            f"Model SHA256: {model_hash}. "
            f"Model size: {model_size_mb:.4f} MB."
        ),
    }

    experiment_log = pd.concat(
        [
            experiment_log,
            pd.DataFrame([final_row]),
        ],
        ignore_index=True,
    )

    experiment_log.to_csv(
        EXPERIMENT_LOG_PATH,
        index=False,
    )

    print("\nEXPERIMENT LOG UPDATED")
    print("Total runs:", len(experiment_log))
    print(
        "FINAL rows:",
        (experiment_log["run_id"] == "FINAL").sum(),
    )

    print("\nSAVED FILES")
    print("Model:", MODEL_PATH)
    print("Predictions:", PREDICTIONS_PATH)
    print("Residual analysis:", RESIDUALS_PATH)
    print("Experiment log:", EXPERIMENT_LOG_PATH)

    print("\nFinal evaluation completed.")


if __name__ == "__main__":
    main()
