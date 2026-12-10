
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

from src.features import build_features


NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_order_frequency",
    "distance_rain_interaction",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]


def _create_preprocessing_pipeline(freq_counts, drop_first):
    """Build the shared feature-engineering and ColumnTransformer pipeline."""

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
                    drop="first" if drop_first else None,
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


def create_eta_preprocessing_pipeline(freq_counts):
    """
    Create the feature-engineering and preprocessing pipeline for linear/ETA models.

    Uses drop="first" one-hot encoding for full-rank linear design matrices.
    The first step must remain the FunctionTransformer so that
    training and serving use identical feature engineering.
    """
    return _create_preprocessing_pipeline(freq_counts, drop_first=True)


def create_tree_preprocessing_pipeline(freq_counts):
    """
    Create the 34-feature preprocessing pipeline for tree-based cancellation models.

    Uses full one-hot encoding (drop=None) so tree splits and SHAP explanations
    retain every categorical level explicitly.
    """
    return _create_preprocessing_pipeline(freq_counts, drop_first=False)
