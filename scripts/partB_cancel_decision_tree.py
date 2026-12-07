
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text

from src.features import build_features


TRAIN_PATH = "data/train.csv"
TEST_PATH = "data/test.csv"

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


def make_tree_pipeline(freq_counts, ccp_alpha=0.0):
    # Full one-hot encoding for tree models.
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                SimpleImputer(strategy="median"),
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        (
                            "imputer",
                            SimpleImputer(strategy="most_frequent"),
                        ),
                        (
                            "encoder",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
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
            ("preprocessing", preprocessing),
            (
                "model",
                DecisionTreeClassifier(
                    criterion="gini",
                    random_state=42,
                    ccp_alpha=ccp_alpha,
                ),
            ),
        ]
    )


def calculate_gini(y):
    probabilities = y.value_counts(normalize=True).values
    return 1 - np.sum(probabilities ** 2)


def main():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    X_train = train.drop(columns=["cancelled"])
    X_test = test.drop(columns=["cancelled"])

    y_train = train["cancelled"]
    y_test = test["cancelled"]

    freq_counts = train["restaurant_id"].value_counts().to_dict()

    print("=" * 70)
    print("CANCELLATION DECISION TREE ANALYSIS")
    print("=" * 70)

    # --------------------------------------------------
    # 1. Unlimited Decision Tree
    # --------------------------------------------------
    unlimited_pipeline = make_tree_pipeline(
        freq_counts,
        ccp_alpha=0.0,
    )

    unlimited_pipeline.fit(X_train, y_train)

    unlimited_train_prob = unlimited_pipeline.predict_proba(X_train)[:, 1]
    unlimited_test_prob = unlimited_pipeline.predict_proba(X_test)[:, 1]

    unlimited_train_pr = average_precision_score(
        y_train, unlimited_train_prob
    )
    unlimited_test_pr = average_precision_score(
        y_test, unlimited_test_prob
    )

    print("\nUNLIMITED DECISION TREE")
    print(f"Train PR-AUC: {unlimited_train_pr:.4f}")
    print(f"Test PR-AUC:  {unlimited_test_pr:.4f}")
    print(
        "Tree depth:",
        unlimited_pipeline.named_steps["model"].get_depth(),
    )
    print(
        "Leaf nodes:",
        unlimited_pipeline.named_steps["model"].get_n_leaves(),
    )

    # --------------------------------------------------
    # 2. Verify root Gini impurity manually
    # --------------------------------------------------
    manual_gini = calculate_gini(y_train)

    tree_root_gini = (
        unlimited_pipeline
        .named_steps["model"]
        .tree_
        .impurity[0]
    )

    print("\nROOT GINI IMPURITY VERIFICATION")
    print(f"Manual Gini:      {manual_gini:.12f}")
    print(f"Tree root Gini:   {tree_root_gini:.12f}")
    print(f"Absolute diff:    {abs(manual_gini - tree_root_gini):.12f}")

    assert np.isclose(
        manual_gini,
        tree_root_gini,
        atol=1e-9,
    )

    print("PASS: Manual Gini matches the tree root impurity.")

    # --------------------------------------------------
    # 3. Cost-complexity pruning path
    # --------------------------------------------------
    print("\nSELECTING PRUNING STRENGTH")

    # Generate candidate alpha values from the training data.
    transformed_train = unlimited_pipeline.named_steps[
        "features"
    ].transform(X_train)

    transformed_train = unlimited_pipeline.named_steps[
        "preprocessing"
    ].transform(transformed_train)

    full_tree = unlimited_pipeline.named_steps["model"]

    pruning_path = full_tree.cost_complexity_pruning_path(
        transformed_train,
        y_train,
    )

    raw_alphas = pruning_path.ccp_alphas

    # Use a manageable set of candidate alphas.
    candidate_alphas = np.unique(
        np.quantile(
            raw_alphas,
            np.linspace(0, 1, 20),
        )
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    alpha_results = []

    for alpha in candidate_alphas:
        candidate_pipeline = make_tree_pipeline(
            freq_counts,
            ccp_alpha=float(alpha),
        )

        scores = cross_val_score(
            candidate_pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="average_precision",
            n_jobs=1,
        )

        alpha_results.append({
            "ccp_alpha": float(alpha),
            "mean_cv_pr_auc": scores.mean(),
            "std_cv_pr_auc": scores.std(ddof=1),
        })

    alpha_df = pd.DataFrame(alpha_results).sort_values(
        "mean_cv_pr_auc",
        ascending=False,
    )

    best_alpha = float(alpha_df.iloc[0]["ccp_alpha"])

    alpha_df.to_csv(
        "reports/partB_cancel_tree_pruning_cv.csv",
        index=False,
    )

    print(alpha_df.head(10).to_string(index=False))
    print(f"\nSelected ccp_alpha: {best_alpha:.10f}")
    print(
        f"Best mean CV PR-AUC: "
        f"{alpha_df.iloc[0]['mean_cv_pr_auc']:.4f}"
    )

    # --------------------------------------------------
    # 4. Fit selected pruned tree
    # --------------------------------------------------
    pruned_pipeline = make_tree_pipeline(
        freq_counts,
        ccp_alpha=best_alpha,
    )

    pruned_pipeline.fit(X_train, y_train)

    pruned_train_prob = pruned_pipeline.predict_proba(X_train)[:, 1]
    pruned_test_prob = pruned_pipeline.predict_proba(X_test)[:, 1]

    pruned_train_pr = average_precision_score(
        y_train, pruned_train_prob
    )
    pruned_test_pr = average_precision_score(
        y_test, pruned_test_prob
    )

    pruned_tree = pruned_pipeline.named_steps["model"]

    print("\nPRUNED DECISION TREE")
    print(f"Train PR-AUC: {pruned_train_pr:.4f}")
    print(f"Test PR-AUC:  {pruned_test_pr:.4f}")
    print(f"Tree depth:   {pruned_tree.get_depth()}")
    print(f"Leaf nodes:   {pruned_tree.get_n_leaves()}")

    # --------------------------------------------------
    # 5. Print readable rules, maximum depth 4
    # --------------------------------------------------
    feature_names = (
        pruned_pipeline
        .named_steps["preprocessing"]
        .get_feature_names_out()
    )

    rules = export_text(
        pruned_tree,
        feature_names=list(feature_names),
        max_depth=4,
        decimals=3,
    )

    print("\nPRUNED TREE RULES (MAXIMUM DISPLAY DEPTH 4)")
    print(rules)

    with open(
        "reports/partB_cancel_tree_rules.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(rules)

    # --------------------------------------------------
    # 6. Save comparison
    # --------------------------------------------------
    comparison = pd.DataFrame([
        {
            "model": "Unlimited Decision Tree",
            "train_pr_auc": unlimited_train_pr,
            "test_pr_auc": unlimited_test_pr,
            "depth": unlimited_pipeline.named_steps["model"].get_depth(),
            "leaves": unlimited_pipeline.named_steps["model"].get_n_leaves(),
        },
        {
            "model": "Pruned Decision Tree",
            "train_pr_auc": pruned_train_pr,
            "test_pr_auc": pruned_test_pr,
            "depth": pruned_tree.get_depth(),
            "leaves": pruned_tree.get_n_leaves(),
        },
    ])

    comparison.to_csv(
        "reports/partB_cancel_tree_comparison.csv",
        index=False,
    )

    print("\nCOMPARISON")
    print(comparison.to_string(index=False))

    print("\nSaved:")
    print("- reports/partB_cancel_tree_pruning_cv.csv")
    print("- reports/partB_cancel_tree_rules.txt")
    print("- reports/partB_cancel_tree_comparison.csv")


if __name__ == "__main__":
    main()


