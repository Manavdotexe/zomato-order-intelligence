
import numpy as np
import pandas as pd
import xgboost as xgb

from scipy.stats import randint, uniform, loguniform

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import (
    train_test_split,
    KFold,
    GridSearchCV,
    RandomizedSearchCV,
)
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

from src.preprocessing import create_eta_preprocessing_pipeline


# --------------------------------------------------
# 1. Fixed training/validation split
# --------------------------------------------------

train = pd.read_csv("data/train.csv")

TARGET = "delivery_time_min"

X = train.drop(columns=[TARGET])
y = train[TARGET]

X_fit, X_val, y_fit, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
)

freq_counts = X_fit["restaurant_id"].value_counts().to_dict()

preprocessing = create_eta_preprocessing_pipeline(freq_counts)

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)


def evaluate_on_validation(name, fitted_pipeline):
    predictions = fitted_pipeline.predict(X_val)

    rmse = np.sqrt(mean_squared_error(y_val, predictions))
    mae = mean_absolute_error(y_val, predictions)
    r2 = r2_score(y_val, predictions)

    print(f"\n{name} — VALIDATION RESULTS")
    print("-" * 45)
    print(f"RMSE: {rmse:.4f} minutes")
    print(f"MAE:  {mae:.4f} minutes")
    print(f"R²:   {r2:.4f}")

    return {
        "model": name,
        "val_rmse": rmse,
        "val_mae": mae,
        "val_r2": r2,
    }


# --------------------------------------------------
# 2. EXHAUSTIVE GRID SEARCH — RANDOM FOREST
# --------------------------------------------------

print("\nRANDOM FOREST — GRID SEARCH")

rf_pipeline = Pipeline(
    steps=[
        *preprocessing.steps,
        (
            "model",
            RandomForestRegressor(
                random_state=42,
                oob_score=True,
                bootstrap=True,
                n_jobs=1,
            ),
        ),
    ]
)

rf_grid = {
    "model__n_estimators": [300, 500],
    "model__max_features": [0.7, 1.0],
    "model__min_samples_leaf": [1, 2],
}

rf_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_grid,
    scoring="neg_root_mean_squared_error",
    cv=cv,
    n_jobs=-1,
    verbose=1,
    return_train_score=True,
)

rf_search.fit(X_fit, y_fit)

print("\nRF BEST PARAMETERS:")
print(rf_search.best_params_)
print(f"Best CV RMSE: {-rf_search.best_score_:.4f}")

rf_validation = evaluate_on_validation(
    "Random Forest Grid Search",
    rf_search.best_estimator_,
)


# --------------------------------------------------
# 3. RANDOMIZED SEARCH — XGBOOST
# --------------------------------------------------

print("\nXGBOOST — RANDOMIZED SEARCH")

xgb_pipeline = Pipeline(
    steps=[
        *preprocessing.steps,
        (
            "model",
            xgb.XGBRegressor(
                objective="reg:squarederror",
                eval_metric="rmse",
                tree_method="hist",
                random_state=42,
                n_jobs=1,
            ),
        ),
    ]
)

xgb_distributions = {
    "model__n_estimators": randint(200, 801),
    "model__max_depth": randint(2, 7),
    "model__learning_rate": loguniform(0.02, 0.15),
    "model__min_child_weight": randint(1, 9),
    "model__subsample": uniform(0.70, 0.30),
    "model__colsample_bytree": uniform(0.70, 0.30),
    "model__reg_lambda": loguniform(0.1, 10),
}

xgb_search = RandomizedSearchCV(
    estimator=xgb_pipeline,
    param_distributions=xgb_distributions,
    n_iter=20,
    scoring="neg_root_mean_squared_error",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1,
    return_train_score=True,
)

xgb_search.fit(X_fit, y_fit)

print("\nXGBOOST BEST PARAMETERS:")
print(xgb_search.best_params_)
print(f"Best CV RMSE: {-xgb_search.best_score_:.4f}")

xgb_validation = evaluate_on_validation(
    "XGBoost Randomized Search",
    xgb_search.best_estimator_,
)


# --------------------------------------------------
# 4. SAVE ALL SEARCH RESULTS
# --------------------------------------------------

rf_results = pd.DataFrame(rf_search.cv_results_)
rf_results["search_model"] = "RandomForest"

xgb_results = pd.DataFrame(xgb_search.cv_results_)
xgb_results["search_model"] = "XGBoost"

search_results = pd.concat(
    [rf_results, xgb_results],
    ignore_index=True,
    sort=False,
)

search_results.to_csv(
    "reports/partB_hyperparameter_search_results.csv",
    index=False,
)

validation_results = pd.DataFrame([
    rf_validation,
    xgb_validation,
])

validation_results.to_csv(
    "reports/partB_tuned_validation_results.csv",
    index=False,
)

print("\nSEARCH SUMMARY")
print("----------------------------")
print(validation_results.to_string(index=False))

print("\nSaved hyperparameter search results.")
