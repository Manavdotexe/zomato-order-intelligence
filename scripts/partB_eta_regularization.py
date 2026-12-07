
import warnings

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.exceptions import ConvergenceWarning

from src.preprocessing import create_eta_preprocessing_pipeline


warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Load training data only.
train = pd.read_csv("data/train.csv")

TARGET = "delivery_time_min"

X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]

freq_counts = train["restaurant_id"].value_counts().to_dict()

preprocessing = create_eta_preprocessing_pipeline(freq_counts)

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Nine logarithmically spaced alpha values.
alphas = np.logspace(-4, 4, 9)

models = {
    "Ridge": lambda alpha: Ridge(alpha=alpha),
    "Lasso": lambda alpha: Lasso(
        alpha=alpha,
        max_iter=100000
    ),
    "ElasticNet": lambda alpha: ElasticNet(
        alpha=alpha,
        l1_ratio=0.5,
        max_iter=100000
    ),
}

all_results = []
best_models = {}

for model_name, model_factory in models.items():

    print(f"\n{model_name} REGRESSION")
    print("-" * 45)

    model_results = []

    for alpha in alphas:

        pipeline = Pipeline(
            steps=[
                *preprocessing.steps,
                ("model", model_factory(alpha))
            ]
        )

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
            return_train_score=False
        )

        fold_rmse = -scores["test_score"]

        result = {
            "model": model_name,
            "alpha": alpha,
            "mean_cv_rmse": fold_rmse.mean(),
            "std_cv_rmse": fold_rmse.std(),
        }

        model_results.append(result)
        all_results.append(result)

        print(
            f"alpha={alpha:.4g} | "
            f"RMSE={fold_rmse.mean():.4f} | "
            f"STD={fold_rmse.std():.4f}"
        )

    results_df = pd.DataFrame(model_results)

    best_result = results_df.loc[
        results_df["mean_cv_rmse"].idxmin()
    ]

    best_alpha = best_result["alpha"]

    best_pipeline = Pipeline(
        steps=[
            *preprocessing.steps,
            ("model", model_factory(best_alpha))
        ]
    )

    best_pipeline.fit(X_train, y_train)

    best_models[model_name] = best_pipeline

    print(f"\nBest alpha: {best_alpha:.4g}")
    print(f"Best CV RMSE: {best_result['mean_cv_rmse']:.4f}")

# Save all CV results.
results_df = pd.DataFrame(all_results)

results_df.to_csv(
    "reports/partB_regularization_cv_results.csv",
    index=False
)

# Inspect Lasso coefficients.
lasso_pipeline = best_models["Lasso"]

feature_names = (
    lasso_pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

lasso_coefficients = lasso_pipeline.named_steps["model"].coef_

zero_count = np.sum(np.isclose(lasso_coefficients, 0))
total_count = len(lasso_coefficients)

print("\nLASSO COEFFICIENT ANALYSIS")
print("-" * 45)
print(f"Total coefficients: {total_count}")
print(f"Zero coefficients: {zero_count}")
print(f"Non-zero coefficients: {total_count - zero_count}")

print("\nFeatures with zero coefficients:")
for name, coefficient in zip(feature_names, lasso_coefficients):
    if np.isclose(coefficient, 0):
        print("-", name)

print("\nBEST REGULARIZED MODELS")
print("-" * 45)

summary = (
    results_df
    .loc[results_df.groupby("model")["mean_cv_rmse"].idxmin()]
    .sort_values("mean_cv_rmse")
)

print(summary.to_string(index=False))

print("\nSaved results to reports/partB_regularization_cv_results.csv")
