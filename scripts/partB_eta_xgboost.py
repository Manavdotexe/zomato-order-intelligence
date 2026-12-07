
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

from src.preprocessing import create_eta_preprocessing_pipeline


# --------------------------------------------------
# 1. Load data and recreate the fixed split
# --------------------------------------------------

train = pd.read_csv("data/train.csv")

TARGET = "delivery_time_min"

X = train.drop(columns=[TARGET])
y = train[TARGET]

X_fit, X_val, y_fit, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training rows:", len(X_fit))
print("Validation rows:", len(X_val))


# --------------------------------------------------
# 2. Fit preprocessing on training subset only
# --------------------------------------------------

freq_counts = X_fit["restaurant_id"].value_counts().to_dict()

preprocessing = create_eta_preprocessing_pipeline(freq_counts)

X_fit_processed = preprocessing.fit_transform(X_fit)
X_val_processed = preprocessing.transform(X_val)

print("Processed training shape:", X_fit_processed.shape)
print("Processed validation shape:", X_val_processed.shape)


# --------------------------------------------------
# 3. Configure XGBoost
# --------------------------------------------------

model = xgb.XGBRegressor(
    n_estimators=1500,
    learning_rate=0.03,
    max_depth=5,
    min_child_weight=3,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_lambda=1.0,
    objective="reg:squarederror",
    eval_metric="rmse",
    early_stopping_rounds=50,
    tree_method="hist",
    random_state=42,
    n_jobs=-1,
)


# --------------------------------------------------
# 4. Train with early stopping
# --------------------------------------------------

print("\nTraining XGBoost with early stopping...")

model.fit(
    X_fit_processed,
    y_fit,
    eval_set=[(X_val_processed, y_val)],
    verbose=False,
)


# --------------------------------------------------
# 5. Evaluate on validation set
# --------------------------------------------------

predictions = model.predict(X_val_processed)

rmse = np.sqrt(mean_squared_error(y_val, predictions))
mae = mean_absolute_error(y_val, predictions)
r2 = r2_score(y_val, predictions)

print("\nXGBOOST RESULTS")
print("----------------------------")
print(f"Best iteration: {model.best_iteration}")
print(f"Best validation RMSE during training: {model.best_score}")
print(f"Validation RMSE: {rmse:.4f} minutes")
print(f"Validation MAE:  {mae:.4f} minutes")
print(f"Validation R²:   {r2:.4f}")


# --------------------------------------------------
# 6. Feature importance
# --------------------------------------------------

feature_names = (
    preprocessing
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": model.feature_importances_,
}).sort_values("importance", ascending=False)

print("\nTOP 10 XGBOOST FEATURES")
print("----------------------------")
print(importance_df.head(10).to_string(index=False))

importance_df.to_csv(
    "reports/partB_xgboost_importance.csv",
    index=False
)

print("\nSaved feature importance report.")
