
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocessing import create_eta_preprocessing_pipeline


# --------------------------------------------------
# 1. Load data and create fixed validation split
# --------------------------------------------------

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

TARGET = "delivery_time_min"

X = train.drop(columns=[TARGET])
y = train[TARGET]

X_test = test.drop(columns=[TARGET])
y_test = test[TARGET]

X_fit, X_val, y_fit, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training rows:", len(X_fit))
print("Validation rows:", len(X_val))
print("Test rows:", len(X_test))


# Frequency counts calculated from the model-training subset.
freq_counts = X_fit["restaurant_id"].value_counts().to_dict()

preprocessing = create_eta_preprocessing_pipeline(freq_counts)


# --------------------------------------------------
# 2. Random Forest pipeline
# --------------------------------------------------

rf = RandomForestRegressor(
    n_estimators=500,
    max_features=1.0,
    min_samples_leaf=2,
    random_state=42,
    oob_score=True,
    n_jobs=-1
)

pipeline = Pipeline(
    steps=[
        *preprocessing.steps,
        ("model", rf)
    ]
)


# --------------------------------------------------
# 3. Train
# --------------------------------------------------

print("\nTraining Random Forest...")

pipeline.fit(X_fit, y_fit)

validation_predictions = pipeline.predict(X_val)


# --------------------------------------------------
# 4. Validation evaluation
# --------------------------------------------------

val_rmse = np.sqrt(
    mean_squared_error(y_val, validation_predictions)
)

val_mae = mean_absolute_error(
    y_val,
    validation_predictions
)

val_r2 = r2_score(
    y_val,
    validation_predictions
)

fitted_rf = pipeline.named_steps["model"]

print("\nRANDOM FOREST VALIDATION RESULTS")
print("--------------------------------")
print(f"OOB R²:          {fitted_rf.oob_score_:.4f}")
print(f"Validation R²:   {val_r2:.4f}")
print(f"Validation RMSE: {val_rmse:.4f} minutes")
print(f"Validation MAE:  {val_mae:.4f} minutes")


# --------------------------------------------------
# 5. Supplementary test evaluation
# --------------------------------------------------

# This evaluates the same model fitted on X_fit.
# The test set is not used for model selection or tuning.

print("\nEvaluating on test data...")

test_predictions = pipeline.predict(X_test)

test_rmse = np.sqrt(
    mean_squared_error(y_test, test_predictions)
)

test_mae = mean_absolute_error(
    y_test,
    test_predictions
)

test_r2 = r2_score(
    y_test,
    test_predictions
)

print("\nRANDOM FOREST TEST RESULTS")
print("--------------------------")
print(f"Test R²:   {test_r2:.4f}")
print(f"Test RMSE: {test_rmse:.4f} minutes")
print(f"Test MAE:  {test_mae:.4f} minutes")


# --------------------------------------------------
# 6. Impurity-based feature importance
# --------------------------------------------------

feature_names = (
    pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

importance = fitted_rf.feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importance
}).sort_values("importance", ascending=False)

print("\nTOP 5 IMPURITY-BASED FEATURES")
print("-----------------------------")
print(importance_df.head(5).to_string(index=False))


# --------------------------------------------------
# 7. Permutation importance on validation data
# --------------------------------------------------

print("\nCalculating permutation importance...")

permutation = permutation_importance(
    pipeline,
    X_val,
    y_val,
    scoring="neg_root_mean_squared_error",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

permutation_df = pd.DataFrame({
    "feature": X_val.columns,
    "importance_mean": permutation.importances_mean,
    "importance_std": permutation.importances_std
}).sort_values("importance_mean", ascending=False)

print("\nTOP 5 PERMUTATION FEATURES")
print("--------------------------")
print(permutation_df.head(5).to_string(index=False))


# --------------------------------------------------
# 8. Save reports
# --------------------------------------------------

importance_df.to_csv(
    "reports/partB_rf_impurity_importance.csv",
    index=False
)

permutation_df.to_csv(
    "reports/partB_rf_permutation_importance.csv",
    index=False
)

print("\nImportance reports saved.")
print("\nRandom Forest evaluation completed.")
