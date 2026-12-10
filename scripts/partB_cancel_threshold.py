
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.preprocessing import create_tree_preprocessing_pipeline


TRAIN_PATH = "data/train.csv"
TEST_PATH = "data/test.csv"
OUTPUT_PATH = "models/cancel_threshold.json"

FALSE_NEGATIVE_COST = 120
FALSE_POSITIVE_COST = 15


def calculate_cost(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    cost = (
        FALSE_NEGATIVE_COST * fn
        + FALSE_POSITIVE_COST * fp
    )

    cost_per_1000 = cost / len(y_true) * 1000

    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_cost": int(cost),
        "cost_per_1000": float(cost_per_1000),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
    }


def make_xgb_pipeline(freq_counts, scale_pos_weight):
    preprocessing = create_tree_preprocessing_pipeline(freq_counts)

    return Pipeline(
        steps=[
            *preprocessing.steps,
            (
                "model",
                XGBClassifier(
                    n_estimators=300,
                    learning_rate=0.05,
                    max_depth=4,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    scale_pos_weight=scale_pos_weight,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def main():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    X_train = train.drop(columns=["cancelled"])
    y_train = train["cancelled"]

    X_test = test.drop(columns=["cancelled"])
    y_test = test["cancelled"]

    freq_counts = train["restaurant_id"].value_counts().to_dict()

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())
    scale_pos_weight = negative_count / positive_count

    model = make_xgb_pipeline(
        freq_counts,
        scale_pos_weight,
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    # Out-of-fold probabilities: every training order is predicted
    # by a model that did not train on that order.
    print("Generating out-of-fold training probabilities...")

    oof_probabilities = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    # Sweep thresholds from 0.05 through 0.95.
    thresholds = np.round(
        np.arange(0.05, 0.951, 0.01),
        2,
    )

    threshold_results = [
        calculate_cost(y_train, oof_probabilities, threshold)
        for threshold in thresholds
    ]

    threshold_df = pd.DataFrame(threshold_results)

    threshold_df.to_csv(
        "reports/partB_cancel_threshold_sweep.csv",
        index=False,
    )

    best_row = threshold_df.loc[
        threshold_df["cost_per_1000"].idxmin()
    ]

    best_threshold = float(best_row["threshold"])

    print("\n" + "=" * 65)
    print("THRESHOLD SELECTION USING TRAINING OOF PREDICTIONS")
    print("=" * 65)

    print("\nBest threshold:")
    print(f"Threshold: {best_threshold:.2f}")
    print(f"OOF cost per 1,000: ₹{best_row['cost_per_1000']:.2f}")
    print(f"OOF precision: {best_row['precision']:.4f}")
    print(f"OOF recall: {best_row['recall']:.4f}")
    print(f"OOF F1: {best_row['f1']:.4f}")

    # Fit the selected model on all training data.
    print("\nFitting XGBoost on the complete training set...")
    model.fit(X_train, y_train)

    # Evaluate the untouched test set once.
    test_probabilities = model.predict_proba(X_test)[:, 1]

    threshold_05 = calculate_cost(
        y_test,
        test_probabilities,
        0.5,
    )

    selected_threshold_result = calculate_cost(
        y_test,
        test_probabilities,
        best_threshold,
    )

    print("\n" + "=" * 65)
    print("TEST SET COMPARISON")
    print("=" * 65)

    for name, result in [
        ("Default threshold 0.50", threshold_05),
        (f"Selected threshold {best_threshold:.2f}", selected_threshold_result),
    ]:
        print(f"\n{name}")
        print(
            f"TN={result['tn']} | FP={result['fp']} | "
            f"FN={result['fn']} | TP={result['tp']}"
        )
        print(f"Cost per 1,000: ₹{result['cost_per_1000']:.2f}")
        print(f"Precision: {result['precision']:.4f}")
        print(f"Recall:    {result['recall']:.4f}")
        print(f"F1:        {result['f1']:.4f}")

    # Save threshold and business-cost configuration.
    Path("models").mkdir(exist_ok=True)

    threshold_config = {
        "model": "XGBoost",
        "threshold": best_threshold,
        "false_negative_cost_inr": FALSE_NEGATIVE_COST,
        "false_positive_cost_inr": FALSE_POSITIVE_COST,
        "selection_method": "5-fold stratified out-of-fold training probabilities",
        "threshold_candidates": [0.05, 0.95, 0.01],
        "oof_cost_per_1000": float(best_row["cost_per_1000"]),
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(threshold_config, file, indent=4)

    print(f"\nSaved threshold configuration: {OUTPUT_PATH}")
    print("Saved threshold sweep: reports/partB_cancel_threshold_sweep.csv")


if __name__ == "__main__":
    main()
