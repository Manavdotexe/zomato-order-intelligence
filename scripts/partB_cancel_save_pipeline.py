
from pathlib import Path
import sys
import hashlib

import joblib
import numpy as np
import pandas as pd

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

TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "test.csv"

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "cancel_pipeline.joblib"

RANDOM_STATE = 42
MAX_SIZE_MB = 25


# ---------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------

def load_data():

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    X_train = train.drop(columns=["cancelled"])
    y_train = train["cancelled"].astype(int)

    X_test = test.drop(columns=["cancelled"])

    return X_train, y_train, X_test


# ---------------------------------------------------------
# 2. CREATE TREE PREPROCESSING PIPELINE
# ---------------------------------------------------------

def create_tree_preprocessing_pipeline(freq_counts):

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
# 3. BUILD FINAL CANCELLATION MODEL
# ---------------------------------------------------------

def build_model(X_train, y_train):

    # Frequency encoding is learned from training data only.
    freq_counts = X_train["restaurant_id"].value_counts().to_dict()

    preprocessing = create_tree_preprocessing_pipeline(
        freq_counts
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

    print("Training final cancellation pipeline...")
    model.fit(X_train, y_train)

    return model


# ---------------------------------------------------------
# 4. CALCULATE SHA256
# ---------------------------------------------------------

def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# ---------------------------------------------------------
# 5. VERIFY SAVED MODEL
# ---------------------------------------------------------

def verify_model(X_test, original_model):

    print("\nVerifying saved model...")

    loaded_model = joblib.load(MODEL_PATH)

    sample = X_test.head(5)

    original_probabilities = original_model.predict_proba(sample)[:, 1]

    loaded_probabilities = loaded_model.predict_proba(sample)[:, 1]

    max_difference = np.max(
        np.abs(original_probabilities - loaded_probabilities)
    )

    print("\nFive test-order predictions:")

    results = pd.DataFrame({
        "order_id": sample["order_id"].values,
        "original_probability": original_probabilities,
        "loaded_probability": loaded_probabilities,
    })

    print(results.to_string(index=False))

    print(
        "\nMaximum prediction difference:",
        f"{max_difference:.12f}",
    )

    assert np.allclose(
        original_probabilities,
        loaded_probabilities,
        atol=1e-10,
        rtol=1e-10,
    ), "Saved model predictions do not match!"

    print("Model reload verification passed.")

    return loaded_model


# ---------------------------------------------------------
# 6. MAIN
# ---------------------------------------------------------

def main():

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Load datasets
    X_train, y_train, X_test = load_data()

    print("Training rows:", len(X_train))
    print("Training cancellation rate:", round(y_train.mean(), 4))

    # Train final pipeline
    model = build_model(X_train, y_train)

    # Verify required pipeline structure
    pipeline_steps = list(model.named_steps.keys())

    print("\nPipeline steps:", pipeline_steps)

    assert pipeline_steps[0] == "features", (
        "Feature engineering must be the first pipeline step."
    )

    assert pipeline_steps[-1] == "model"

    # Save model
    joblib.dump(
        model,
        MODEL_PATH,
        compress=3,
    )

    # File size
    size_bytes = MODEL_PATH.stat().st_size
    size_mb = size_bytes / (1024 * 1024)

    # Hash
    sha256 = calculate_sha256(MODEL_PATH)

    print("\nMODEL ARTIFACT DETAILS")
    print("Path:", MODEL_PATH)
    print(f"Size: {size_mb:.4f} MB")
    print("SHA256:", sha256)

    assert size_mb < MAX_SIZE_MB, (
        f"Model exceeds {MAX_SIZE_MB} MB."
    )

    # Reload and verify predictions
    verify_model(
        X_test=X_test,
        original_model=model,
    )

    print("\nFinal cancellation pipeline saved successfully.")


if __name__ == "__main__":
    main()
