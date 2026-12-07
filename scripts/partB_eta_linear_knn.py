
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from src.preprocessing import create_eta_preprocessing_pipeline


# --------------------------------------------------
# 1. Load training data
# --------------------------------------------------

train = pd.read_csv("data/train.csv")

TARGET = "delivery_time_min"

X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]

# Calculate restaurant frequencies using training data only.
freq_counts = train["restaurant_id"].value_counts().to_dict()

# Cross-validation configuration.
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Preprocessing pipeline.
preprocessing = create_eta_preprocessing_pipeline(freq_counts)


# --------------------------------------------------
# 2. Linear Regression
# --------------------------------------------------

linear_pipeline = Pipeline(
    steps=[
        *preprocessing.steps,
        ("model", LinearRegression())
    ]
)

linear_results = cross_validate(
    linear_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
    return_train_score=False
)

linear_rmse = -linear_results["test_score"]

print("\nLINEAR REGRESSION — 5-FOLD CV")
print("--------------------------------")
print(f"Mean CV RMSE: {linear_rmse.mean():.4f} minutes")
print(f"Std CV RMSE:  {linear_rmse.std():.4f} minutes")


# Fit on all training data to inspect coefficients.
linear_fitted = clone(linear_pipeline)
linear_fitted.fit(X_train, y_train)

feature_names = (
    linear_fitted
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

coefficients = linear_fitted.named_steps["model"].coef_

coefficient_table = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients,
    "absolute_coefficient": np.abs(coefficients)
})

top_three = coefficient_table.sort_values(
    "absolute_coefficient",
    ascending=False
).head(3)

print("\nTOP 3 LINEAR REGRESSION COEFFICIENTS")
print("------------------------------------")
print(top_three.to_string(index=False))


# --------------------------------------------------
# 3. KNN Regression — K = 3, 5, ..., 31
# --------------------------------------------------

print("\nKNN REGRESSION — 5-FOLD CV")
print("---------------------------")

knn_results = []

for k in range(3, 32, 2):

    knn_pipeline = Pipeline(
        steps=[
            *preprocessing.steps,
            ("model", KNeighborsRegressor(
                n_neighbors=k,
                weights="uniform",
                metric="minkowski",
                p=2
            ))
        ]
    )

    results = cross_validate(
        knn_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        return_train_score=False
    )

    fold_rmse = -results["test_score"]

    knn_results.append({
        "k": k,
        "mean_cv_rmse": fold_rmse.mean(),
        "std_cv_rmse": fold_rmse.std()
    })

knn_table = pd.DataFrame(knn_results)

print(knn_table.to_string(index=False))

best_knn = knn_table.loc[
    knn_table["mean_cv_rmse"].idxmin()
]

print("\nBEST KNN CONFIGURATION")
print("----------------------")
print(f"Best K: {int(best_knn['k'])}")
print(f"Mean CV RMSE: {best_knn['mean_cv_rmse']:.4f} minutes")
print(f"Std CV RMSE:  {best_knn['std_cv_rmse']:.4f} minutes")


# --------------------------------------------------
# 4. Save experiment results
# --------------------------------------------------

knn_table.to_csv(
    "reports/partB_knn_cv_results.csv",
    index=False
)

print("\nSaved KNN CV results to reports/partB_knn_cv_results.csv")
