
import ast
import hashlib
import json
from pathlib import Path

import pandas as pd


# -------------------------------------------------
# PATHS
# -------------------------------------------------

DATA_PATH = Path("data/train.csv")
SEARCH_PATH = Path("reports/partB_hyperparameter_search_results.csv")
OUTPUT_PATH = Path("experiments/experiment_log.csv")


# -------------------------------------------------
# SAFE PARAMETER PARSER
# -------------------------------------------------

def parse_params(raw):
    """
    Parse parameter dictionaries saved by sklearn.

    Handles NumPy scalar representations such as:
    np.float64(0.7), np.int64(5)

    Does not execute arbitrary expressions.
    """

    class NumpyLiteralNormalizer(ast.NodeTransformer):

        def visit_Call(self, node):
            allowed = {
                "float64",
                "float32",
                "int64",
                "int32",
            }

            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "np"
                and node.func.attr in allowed
                and len(node.args) == 1
                and not node.keywords
            ):
                return self.visit(node.args[0])

            raise ValueError(
                f"Unsupported expression in params: {ast.dump(node)}"
            )

    tree = ast.parse(raw, mode="eval")
    tree = NumpyLiteralNormalizer().visit(tree)
    ast.fix_missing_locations(tree)

    return ast.literal_eval(tree)


# -------------------------------------------------
# DATA VERSION
# -------------------------------------------------

def get_data_version():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Check that data/train.csv exists."
        )

    return hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()


# -------------------------------------------------
# JSON PARAMETER SERIALIZATION
# -------------------------------------------------

def json_params(params):
    return json.dumps(
        params,
        sort_keys=True,
        default=float,
    )


# -------------------------------------------------
# EXPERIMENT ROW
# -------------------------------------------------

def make_row(
    run_id,
    model,
    data_version,
    params,
    cv_rmse_mean=None,
    cv_rmse_std=None,
    val_rmse=None,
    notes="",
):
    return {
        "run_id": run_id,
        "model": model,
        "data_version": data_version,
        "params_json": json_params(params),
        "cv_rmse_mean": cv_rmse_mean,
        "cv_rmse_std": cv_rmse_std,
        "val_rmse": val_rmse,
        "test_rmse": None,
        "test_mae": None,
        "test_r2": None,
        "notes": notes,
    }


# -------------------------------------------------
# MAIN
# -------------------------------------------------

def main():

    print("Building experiment log...")

    # Get data hash
    data_version = get_data_version()

    print("Data SHA256:", data_version)

    # Load hyperparameter search results
    if not SEARCH_PATH.exists():
        raise FileNotFoundError(
            f"{SEARCH_PATH} not found. Run the tuning script first."
        )

    search_df = pd.read_csv(SEARCH_PATH)

    rows = []

    # -------------------------------------------------
    # 1. RANDOM FOREST AND XGBOOST SEARCH CONFIGURATIONS
    # -------------------------------------------------

    for _, result in search_df.iterrows():

        model_type = result["search_model"]

        if model_type == "RandomForest":
            model_name = "Random Forest"
            prefix = "RF_GRID"

        elif model_type == "XGBoost":
            model_name = "XGBoost"
            prefix = "XGB_RANDOM"

        else:
            raise ValueError(
                f"Unknown search model: {model_type}"
            )

        # Parse parameters safely
        params = parse_params(result["params"])

        # sklearn uses negative RMSE for scoring.
        # Convert back to positive RMSE.
        cv_rmse = -float(result["mean_test_score"])
        cv_std = float(result["std_test_score"])

        # Only the best configuration from each search
        # has an actual fixed-validation evaluation.
        is_best = int(result["rank_test_score"]) == 1

        if model_type == "RandomForest" and is_best:

            val_rmse = 6.274760

            notes = (
                "Best GridSearchCV candidate; "
                "evaluated on fixed validation split."
            )

        elif model_type == "XGBoost" and is_best:

            val_rmse = 6.063554

            notes = (
                "Best RandomizedSearchCV candidate; "
                "evaluated on fixed validation split."
            )

        else:

            val_rmse = None

            notes = (
                "Cross-validation candidate; "
                "not separately evaluated on validation set."
            )

        run_id = f"{prefix}_{len(rows) + 1:03d}"

        rows.append(
            make_row(
                run_id=run_id,
                model=model_name,
                data_version=data_version,
                params=params,
                cv_rmse_mean=cv_rmse,
                cv_rmse_std=cv_std,
                val_rmse=val_rmse,
                notes=notes,
            )
        )

    # -------------------------------------------------
    # 2. LINEAR REGRESSION
    # -------------------------------------------------

    rows.append(
        make_row(
            run_id="LINEAR_001",
            model="Linear Regression",
            data_version=data_version,
            params={},
            cv_rmse_mean=5.9965,
            cv_rmse_std=0.1558,
            notes="Five-fold shuffled KFold cross-validation.",
        )
    )

    # -------------------------------------------------
    # 3. KNN REGRESSION
    # -------------------------------------------------

    knn_results = [
        (3, 8.437558, 0.160236),
        (5, 7.959461, 0.205505),
        (7, 7.797823, 0.215364),
        (9, 7.729529, 0.219140),
        (11, 7.683952, 0.208353),
        (13, 7.679412, 0.199461),
        (15, 7.677038, 0.205631),
        (17, 7.679783, 0.201905),
        (19, 7.695507, 0.211163),
        (21, 7.700184, 0.215331),
        (23, 7.716566, 0.220788),
        (25, 7.731245, 0.216810),
        (27, 7.743568, 0.225902),
        (29, 7.767462, 0.226616),
        (31, 7.778349, 0.225533),
    ]

    for k, cv_rmse, cv_std in knn_results:

        rows.append(
            make_row(
                run_id=f"KNN_K{k:02d}",
                model="KNN Regressor",
                data_version=data_version,
                params={"n_neighbors": k},
                cv_rmse_mean=cv_rmse,
                cv_rmse_std=cv_std,
                notes="Five-fold shuffled KFold cross-validation.",
            )
        )

    # -------------------------------------------------
    # 4. REGULARIZATION MODELS
    # -------------------------------------------------

    regularization_results = [
        {
            "run_id": "RIDGE_001",
            "model": "Ridge",
            "params": {"alpha": 1.0},
            "cv_rmse": 5.9965,
            "cv_std": 0.1558,
        },
        {
            "run_id": "LASSO_001",
            "model": "Lasso",
            "params": {"alpha": 0.01},
            "cv_rmse": 5.9918,
            "cv_std": 0.1544,
            "val_rmse": 6.0153,
        },
        {
            "run_id": "ELASTICNET_001",
            "model": "ElasticNet",
            "params": {"alpha": 0.001},
            "cv_rmse": 5.9962,
            "cv_std": 0.1558,
        },
    ]

    for item in regularization_results:

        rows.append(
            make_row(
                run_id=item["run_id"],
                model=item["model"],
                data_version=data_version,
                params=item["params"],
                cv_rmse_mean=item["cv_rmse"],
                cv_rmse_std=item["cv_std"],
                val_rmse=item.get("val_rmse"),
                notes=(
                    "Regularization model; five-fold CV. "
                    "Lasso also evaluated on fixed validation split."
                ),
            )
        )

    # -------------------------------------------------
    # 5. INITIAL RANDOM FOREST VALIDATION EXPERIMENT
    # -------------------------------------------------

    rows.append(
        make_row(
            run_id="RF_DEFAULT_001",
            model="Random Forest",
            data_version=data_version,
            params={
                "n_estimators": 500,
                "max_features": 1.0,
                "min_samples_leaf": 2,
                "oob_score": True,
            },
            val_rmse=6.3055,
            notes=(
                "Initial Random Forest; fixed validation split. "
                "OOB R2 = 0.8085."
            ),
        )
    )

    # -------------------------------------------------
    # 6. INITIAL XGBOOST EARLY STOPPING EXPERIMENT
    # -------------------------------------------------

    rows.append(
        make_row(
            run_id="XGB_EARLYSTOP_001",
            model="XGBoost",
            data_version=data_version,
            params={
                "learning_rate": 0.03,
                "max_depth": 5,
                "min_child_weight": 3,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "reg_lambda": 1,
                "best_iteration": 207,
                "early_stopping_rounds": 50,
            },
            val_rmse=6.1127,
            notes=(
                "Initial XGBoost with early stopping "
                "on fixed validation split."
            ),
        )
    )

    # -------------------------------------------------
    # 7. CREATE DATAFRAME
    # -------------------------------------------------

    columns = [
        "run_id",
        "model",
        "data_version",
        "params_json",
        "cv_rmse_mean",
        "cv_rmse_std",
        "val_rmse",
        "test_rmse",
        "test_mae",
        "test_r2",
        "notes",
    ]

    log_df = pd.DataFrame(
        rows,
        columns=columns,
    )

    # -------------------------------------------------
    # 8. VALIDATE BEFORE SAVING
    # -------------------------------------------------

    if log_df["run_id"].duplicated().any():
        raise ValueError("Duplicate run IDs detected.")

    if log_df["data_version"].nunique() != 1:
        raise ValueError("Inconsistent data versions detected.")

    if len(data_version) != 64:
        raise ValueError("Invalid SHA256 hash.")

    if log_df["test_rmse"].notna().any():
        raise ValueError("Test RMSE should remain blank before final evaluation.")

    if log_df["test_mae"].notna().any():
        raise ValueError("Test MAE should remain blank before final evaluation.")

    if log_df["test_r2"].notna().any():
        raise ValueError("Test R2 should remain blank before final evaluation.")

    # -------------------------------------------------
    # 9. SAVE
    # -------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # -------------------------------------------------
    # 10. SUMMARY
    # -------------------------------------------------

    print("\nEXPERIMENT LOG CREATED")
    print("----------------------")

    print("Total experiment runs:", len(log_df))
    print("Unique run IDs:", log_df["run_id"].nunique())
    print("Unique data hashes:", log_df["data_version"].nunique())

    print(
        "All test metrics blank:",
        log_df[
            ["test_rmse", "test_mae", "test_r2"]
        ].isna().all().all(),
    )

    print("\nRuns by model:")
    print(log_df["model"].value_counts().to_string())

    print("\nSaved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
