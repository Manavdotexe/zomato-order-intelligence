
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import shap

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

from xgboost import XGBClassifier


# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features import build_features
from src.preprocessing import NUMERIC_FEATURES, CATEGORICAL_FEATURES

RANDOM_STATE = 42

TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "test.csv"

REPORTS_DIR = PROJECT_ROOT / "reports"

GLOBAL_REPORT_PATH = REPORTS_DIR / "partB_cancel_shap_global.csv"
INDIVIDUAL_REPORT_PATH = REPORTS_DIR / "partB_cancel_shap_individual.csv"


# ---------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------

def load_data():

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    X_train = train.drop(columns=["cancelled"])
    y_train = train["cancelled"].astype(int)

    X_test = test.drop(columns=["cancelled"])
    y_test = test["cancelled"].astype(int)

    return X_train, y_train, X_test, y_test


# ---------------------------------------------------------
# 2. BUILD PREPROCESSING PIPELINE FOR XGBOOST
# ---------------------------------------------------------

def create_tree_preprocessing_pipeline(freq_counts):
    """
    Create preprocessing for tree-based models.

    FunctionTransformer remains the first step.
    Full one-hot encoding is used for categorical variables.
    """

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0,
    )

    return Pipeline(
        steps=[
            (
                "features",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            ("preprocessor", preprocessor),
        ]
    )


# ---------------------------------------------------------
# 3. TRAIN XGBOOST MODEL
# ---------------------------------------------------------

def build_model(X_train, y_train):

    freq_counts = X_train["restaurant_id"].value_counts().to_dict()

    preprocessing = create_tree_preprocessing_pipeline(
        freq_counts=freq_counts
    )

    scale_pos_weight = (
        (y_train == 0).sum() / (y_train == 1).sum()
    )

    xgb_model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model = Pipeline(
        steps=[
            *preprocessing.steps,
            ("model", xgb_model),
        ]
    )

    print("Training XGBoost on the complete training set...")

    model.fit(X_train, y_train)

    return model


# ---------------------------------------------------------
# 4. TRANSFORM TEST DATA
# ---------------------------------------------------------

def transform_test_data(model, X_test):

    # All steps except the final XGBoost classifier
    preprocessing_pipeline = model[:-1]

    X_test_transformed = preprocessing_pipeline.transform(X_test)

    # Get names directly from the ColumnTransformer.
    # FunctionTransformer does not need to provide feature names.
    feature_names = (
        model.named_steps["preprocessor"].get_feature_names_out()
    )

    assert X_test_transformed.shape[1] == len(feature_names)

    return X_test_transformed, feature_names


# ---------------------------------------------------------
# 5. CALCULATE SHAP VALUES
# ---------------------------------------------------------

def calculate_shap_values(xgb_model, X_test_transformed):

    print("\nCalculating SHAP values...")

    explainer = shap.TreeExplainer(
        xgb_model,
        model_output="raw",
    )

    explanation = explainer(X_test_transformed)

    shap_values = np.asarray(explanation.values)

    # Handle SHAP output with an additional class dimension.
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    expected_values = np.asarray(
        explainer.expected_value
    ).reshape(-1)

    base_value = float(expected_values[-1])

    return shap_values, base_value


# ---------------------------------------------------------
# 6. GLOBAL SHAP FEATURE IMPORTANCE
# ---------------------------------------------------------

def save_global_importance(shap_values, feature_names):

    importance = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
    })

    importance = importance.sort_values(
        by="mean_abs_shap",
        ascending=False,
    ).reset_index(drop=True)

    importance.to_csv(
        GLOBAL_REPORT_PATH,
        index=False,
    )

    print("\nGLOBAL TOP 5 SHAP FEATURES")

    print(
        importance.head(5).to_string(index=False)
    )

    print(f"\nSaved: {GLOBAL_REPORT_PATH}")

    return importance


# ---------------------------------------------------------
# 7. SELECT REPRESENTATIVE TEST ORDERS
# ---------------------------------------------------------

def select_representative_orders(probabilities):

    highest_idx = int(np.argmax(probabilities))

    median_probability = np.median(probabilities)

    median_idx = int(
        np.argmin(
            np.abs(probabilities - median_probability)
        )
    )

    lowest_idx = int(np.argmin(probabilities))

    return [
        ("Highest risk", highest_idx),
        ("Near median risk", median_idx),
        ("Lowest risk", lowest_idx),
    ]


# ---------------------------------------------------------
# 8. INDIVIDUAL ORDER EXPLANATIONS
# ---------------------------------------------------------

def analyse_individual_orders(
    X_test,
    y_test,
    X_test_transformed,
    probabilities,
    raw_predictions,
    shap_values,
    feature_names,
    base_value,
):

    selected_orders = select_representative_orders(
        probabilities
    )

    individual_rows = []

    print("\nINDIVIDUAL ORDER EXPLANATIONS")

    for risk_label, row_idx in selected_orders:

        order_id = X_test.iloc[row_idx]["order_id"]

        actual = int(y_test.iloc[row_idx])

        probability = float(probabilities[row_idx])

        raw_output = float(raw_predictions[row_idx])

        contributions = shap_values[row_idx]

        reconstructed_output = (
            base_value + contributions.sum()
        )

        reconstruction_difference = abs(
            reconstructed_output - raw_output
        )

        print("\n" + "=" * 65)

        print(f"Risk category: {risk_label}")
        print(f"Order ID: {order_id}")
        print(f"Actual cancellation: {actual}")

        print(
            f"Predicted cancellation probability: {probability:.6f}"
        )

        print(f"Base value (log odds): {base_value:.6f}")
        print(f"Model output (log odds): {raw_output:.6f}")

        print(
            "Reconstruction difference: "
            f"{reconstruction_difference:.10f}"
        )

        # Verify additive SHAP reconstruction.
        assert reconstruction_difference < 1e-4, (
            f"SHAP reconstruction failed for order {order_id}"
        )

        top_indices = np.argsort(
            np.abs(contributions)
        )[::-1][:3]

        print("\nTop 3 contributing features:")

        for feature_idx in top_indices:

            feature_name = feature_names[feature_idx]

            shap_value = float(
                contributions[feature_idx]
            )

            feature_value = X_test_transformed[
                row_idx, feature_idx
            ]

            direction = (
                "increases cancellation risk"
                if shap_value > 0
                else "decreases cancellation risk"
            )

            print(
                f"  {feature_name}: "
                f"value={feature_value}, "
                f"SHAP={shap_value:+.6f} "
                f"({direction})"
            )

            individual_rows.append({
                "risk_category": risk_label,
                "order_id": order_id,
                "actual_cancelled": actual,
                "predicted_probability": probability,
                "base_value_log_odds": base_value,
                "raw_output_log_odds": raw_output,
                "feature": feature_name,
                "feature_value": feature_value,
                "shap_value": shap_value,
                "direction": direction,
                "reconstruction_difference": reconstruction_difference,
            })

    individual_df = pd.DataFrame(individual_rows)

    individual_df.to_csv(
        INDIVIDUAL_REPORT_PATH,
        index=False,
    )

    print(f"\nSaved: {INDIVIDUAL_REPORT_PATH}")

    return individual_df


# ---------------------------------------------------------
# 9. MAIN
# ---------------------------------------------------------

def main():

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Load datasets
    X_train, y_train, X_test, y_test = load_data()

    print("Training rows:", len(X_train))
    print("Test rows:", len(X_test))

    print(
        "Training cancellation rate:",
        round(y_train.mean(), 4),
    )

    # Train model
    model = build_model(X_train, y_train)

    # Transform test data
    X_test_transformed, feature_names = transform_test_data(
        model,
        X_test,
    )

    print(
        "\nTransformed test shape:",
        X_test_transformed.shape,
    )

    print(
        "Number of feature names:",
        len(feature_names),
    )

    # Extract XGBoost classifier
    xgb_model = model.named_steps["model"]

    # Calculate SHAP values
    shap_values, base_value = calculate_shap_values(
        xgb_model,
        X_test_transformed,
    )

    assert shap_values.shape == X_test_transformed.shape

    # Global feature importance
    save_global_importance(
        shap_values,
        feature_names,
    )

    # Predicted probabilities
    probabilities = model.predict_proba(X_test)[:, 1]

    # Raw XGBoost output = log odds
    raw_predictions = xgb_model.predict(
        X_test_transformed,
        output_margin=True,
    )

    # Individual explanations
    analyse_individual_orders(
        X_test=X_test,
        y_test=y_test,
        X_test_transformed=X_test_transformed,
        probabilities=probabilities,
        raw_predictions=raw_predictions,
        shap_values=shap_values,
        feature_names=feature_names,
        base_value=base_value,
    )

    print("\nSHAP analysis completed successfully.")
    print("All reconstruction assertions passed.")


if __name__ == "__main__":
    main()
