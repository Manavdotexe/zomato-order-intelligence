
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier

from src.preprocessing import create_eta_preprocessing_pipeline


TRAIN_PATH = "data/train.csv"
OUTPUT_PATH = "reports/partB_cancel_cv_results.csv"


def main():
    train = pd.read_csv(TRAIN_PATH)

    X_train = train.drop(columns=["cancelled"])
    y_train = train["cancelled"]

    # Learn restaurant frequencies from training data only.
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    preprocessing = create_eta_preprocessing_pipeline(freq_counts)

    # Identical stratified folds for every approach.
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())
    scale_pos_weight = negative_count / positive_count

    models = {
        "Default Logistic Regression": Pipeline(
            steps=[
                *preprocessing.steps,
                ("model", LogisticRegression()),
            ]
        ),

        "Balanced Logistic Regression": Pipeline(
            steps=[
                *preprocessing.steps,
                (
                    "model",
                    LogisticRegression(class_weight="balanced"),
                ),
            ]
        ),

        "Logistic Regression + SMOTE": ImbPipeline(
            steps=[
                *preprocessing.steps,
                ("smote", SMOTE(random_state=42)),
                ("model", LogisticRegression()),
            ]
        ),

        "Random Forest Balanced": Pipeline(
            steps=[
                *preprocessing.steps,
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),

        "XGBoost": Pipeline(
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
        ),
    }

    scoring = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
    }

    results = []

    print("=" * 75)
    print("CANCELLATION CLASSIFICATION: STRATIFIED 5-FOLD CROSS-VALIDATION")
    print("=" * 75)
    print(f"Training rows: {len(X_train)}")
    print(f"Cancelled orders: {positive_count}")
    print(f"Non-cancelled orders: {negative_count}")
    print(f"XGBoost scale_pos_weight: {scale_pos_weight:.4f}")
    print("\nAll five approaches use identical folds.")
    print("Scoring models. This may take a few minutes...")

    for name, model in models.items():
        print(f"\nEvaluating: {name}")

        scores = cross_validate(
            estimator=model,
            X=X_train,
            y=y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
            n_jobs=1,
            error_score="raise",
        )

        row = {
            "model": name,
            "precision_mean": scores["test_precision"].mean(),
            "recall_mean": scores["test_recall"].mean(),
            "f1_mean": scores["test_f1"].mean(),
            "pr_auc_mean": scores["test_pr_auc"].mean(),
            "pr_auc_std": scores["test_pr_auc"].std(ddof=1),
            "roc_auc_mean": scores["test_roc_auc"].mean(),
        }

        results.append(row)

        print(
            f"PR-AUC: {row['pr_auc_mean']:.4f} "
            f"+/- {row['pr_auc_std']:.4f}"
        )
        print(f"Precision: {row['precision_mean']:.4f}")
        print(f"Recall:    {row['recall_mean']:.4f}")
        print(f"F1:        {row['f1_mean']:.4f}")
        print(f"ROC-AUC:   {row['roc_auc_mean']:.4f}")

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        "pr_auc_mean",
        ascending=False,
    ).reset_index(drop=True)

    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 75)
    print("FINAL MODEL COMPARISON — SORTED BY MEAN PR-AUC")
    print("=" * 75)
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\nSaved results to: {OUTPUT_PATH}")
    print("\nBest mean PR-AUC model:")
    print(results_df.iloc[0]["model"])


if __name__ == "__main__":
    main()
