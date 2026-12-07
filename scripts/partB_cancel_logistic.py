
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.pipeline import Pipeline

from src.preprocessing import create_eta_preprocessing_pipeline


TRAIN_PATH = "data/train.csv"
TEST_PATH = "data/test.csv"


def evaluate_model(name, model, X_test, y_test):
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    sklearn_precision = precision_score(
        y_test, predictions, zero_division=0
    )
    sklearn_recall = recall_score(
        y_test, predictions, zero_division=0
    )
    sklearn_f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    # Verify manual calculations against sklearn.
    assert np.isclose(precision, sklearn_precision)
    assert np.isclose(recall, sklearn_recall)
    assert np.isclose(f1, sklearn_f1)

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("\nConfusion Matrix:")
    print(f"TN: {tn} | FP: {fp}")
    print(f"FN: {fn} | TP: {tp}")

    print("\nMetrics at threshold 0.5:")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\nManual calculation verification:")
    print("Precision matches sklearn:", np.isclose(precision, sklearn_precision))
    print("Recall matches sklearn:   ", np.isclose(recall, sklearn_recall))
    print("F1 matches sklearn:       ", np.isclose(f1, sklearn_f1))

    return probabilities, predictions


def main():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    y_train = train["cancelled"]
    y_test = test["cancelled"]

    X_train = train.drop(columns=["cancelled"])
    X_test = test.drop(columns=["cancelled"])

    # Frequency counts are learned from training data only.
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    preprocessing = create_eta_preprocessing_pipeline(freq_counts)

    # 1. Default Logistic Regression
    default_model = Pipeline(
        steps=[
            *preprocessing.steps,
            ("model", LogisticRegression()),
        ]
    )

    default_model.fit(X_train, y_train)

    default_prob, default_pred = evaluate_model(
        "DEFAULT LOGISTIC REGRESSION",
        default_model,
        X_test,
        y_test,
    )

    # 2. Balanced Logistic Regression
    balanced_model = Pipeline(
        steps=[
            *preprocessing.steps,
            (
                "model",
                LogisticRegression(class_weight="balanced"),
            ),
        ]
    )

    balanced_model.fit(X_train, y_train)

    balanced_prob, balanced_pred = evaluate_model(
        "BALANCED LOGISTIC REGRESSION",
        balanced_model,
        X_test,
        y_test,
    )

    # Compare probability and class prediction for five test orders.
    comparison = pd.DataFrame({
        "order_id": test["order_id"].head(5),
        "actual_cancelled": y_test.head(5).values,
        "default_probability": default_prob[:5],
        "default_prediction": default_pred[:5],
        "balanced_probability": balanced_prob[:5],
        "balanced_prediction": balanced_pred[:5],
    })

    print("\n" + "=" * 60)
    print("FIRST FIVE TEST ORDERS")
    print("=" * 60)
    print(comparison.to_string(index=False))

    comparison.to_csv(
        "reports/partB_cancel_first_five_predictions.csv",
        index=False,
    )

    print("\nSaved first-five prediction comparison.")


if __name__ == "__main__":
    main()
