
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import create_eta_preprocessing_pipeline

TRAIN_PATH = "data/train.csv"
TEST_PATH = "data/test.csv"

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

y_train = train["cancelled"]
y_test = test["cancelled"]

# ---------------------------------------------------------
# MODEL 1: INTENTIONALLY LEAKY
# Retains refund_issued and delivery_time_min.
# This is a demonstration only, NOT a valid production model.
# ---------------------------------------------------------

identifier_columns = [
    "cancelled",
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
]

X_train_leaky = train.drop(
    columns=identifier_columns,
    errors="ignore",
)
X_test_leaky = test.drop(
    columns=identifier_columns,
    errors="ignore",
)

numeric_columns = X_train_leaky.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = X_train_leaky.select_dtypes(
    exclude=["number"]
).columns.tolist()

leaky_preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            ),
            numeric_columns,
        ),
        (
            "categorical",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ]
            ),
            categorical_columns,
        ),
    ],
    remainder="drop",
)

leaky_model = Pipeline(
    steps=[
        ("preprocessing", leaky_preprocessor),
        ("model", LogisticRegression()),
    ]
)

leaky_model.fit(X_train_leaky, y_train)

leaky_probabilities = leaky_model.predict_proba(
    X_test_leaky
)[:, 1]

leaky_auc = roc_auc_score(y_test, leaky_probabilities)

# ---------------------------------------------------------
# MODEL 2: LEAK-FREE
# Uses the same feature engineering and preprocessing design
# as the ETA model. build_features removes outcome columns.
# ---------------------------------------------------------

freq_counts = train["restaurant_id"].value_counts().to_dict()

preprocessing = create_eta_preprocessing_pipeline(freq_counts)

leak_free_model = Pipeline(
    steps=[
        *preprocessing.steps,
        ("model", LogisticRegression()),
    ]
)

X_train_clean = train.drop(columns=["cancelled"])
X_test_clean = test.drop(columns=["cancelled"])

leak_free_model.fit(X_train_clean, y_train)

leak_free_probabilities = leak_free_model.predict_proba(
    X_test_clean
)[:, 1]

leak_free_auc = roc_auc_score(
    y_test,
    leak_free_probabilities,
)

# ---------------------------------------------------------
# RESULTS
# ---------------------------------------------------------

print("=" * 60)
print("CANCELLATION CLASSIFIER: LEAKAGE DEMONSTRATION")
print("=" * 60)

print("\nLEAKY MODEL FEATURES")
print("Included delivery_time_min:", "delivery_time_min" in X_train_leaky.columns)
print("Included refund_issued:", "refund_issued" in X_train_leaky.columns)

print("\nTEST ROC-AUC")
print(f"Intentionally leaky logistic regression: {leaky_auc:.4f}")
print(f"Leak-free logistic regression:           {leak_free_auc:.4f}")

print(f"\nROC-AUC difference: {leaky_auc - leak_free_auc:.4f}")

print("\nIMPORTANT")
print("The leaky model is invalid for order-time prediction.")
print("Only the leak-free model is eligible for further evaluation.")
