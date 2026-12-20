import numpy as np
import pandas as pd
import pytest

import scripts.partC_anomaly as partc_anomaly
from src.recommender import ItemBasedCollaborativeFilter, calculate_sparsity
from src.segmentation import (
    CUSTOMER_FEATURES,
    compute_dunn_index,
    evaluate_kmeans,
    load_customer_features,
    standardise_features,
)


# ---------------------------------------------------------------------------
# Segmentation tests (src/segmentation.py)
# ---------------------------------------------------------------------------


def _sample_customers_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4, 5, 6],
            "city": ["Mumbai", "Delhi", "Pune", "Mumbai", "Delhi", "Pune"],
            "monthly_orders": [2.0, 3.0, 2.5, 14.0, 15.0, 14.5],
            "avg_order_value_inr": [300.0, 320.0, 310.0, 1100.0, 1150.0, 1120.0],
            "promo_share": [0.8, 0.7, 0.75, 0.1, 0.15, 0.12],
            "late_night_share": [0.05, 0.1, 0.08, 0.7, 0.75, 0.72],
        }
    )


def test_load_customer_features_valid_and_validation_errors(tmp_path):
    valid_path = tmp_path / "customers_valid.csv"
    df_in = _sample_customers_df()
    df_in.to_csv(valid_path, index=False)

    df_out, X = load_customer_features(valid_path)
    assert len(df_out) == 6
    assert list(X.columns) == CUSTOMER_FEATURES
    assert all(np.issubdtype(dt, np.floating) for dt in X.dtypes)

    missing_col_path = tmp_path / "customers_missing_col.csv"
    df_in.drop(columns=["promo_share"]).to_csv(missing_col_path, index=False)
    with pytest.raises(ValueError, match="Missing columns"):
        load_customer_features(missing_col_path)

    nan_path = tmp_path / "customers_nan.csv"
    df_nan = df_in.copy()
    df_nan.loc[0, "monthly_orders"] = np.nan
    df_nan.to_csv(nan_path, index=False)
    with pytest.raises(ValueError, match="missing values"):
        load_customer_features(nan_path)

    inf_path = tmp_path / "customers_inf.csv"
    df_inf = df_in.copy()
    df_inf.loc[1, "avg_order_value_inr"] = np.inf
    df_inf.to_csv(inf_path, index=False)
    with pytest.raises(ValueError, match="non-finite"):
        load_customer_features(inf_path)


def test_compute_dunn_index_known_clusters_and_single_cluster_error():
    # Cluster 0 intra max = 1.0; Cluster 1 intra max = 2.0; min inter = 3.0 -> 3.0 / 2.0 = 1.5
    X = np.array([[0.0, 0.0], [1.0, 0.0], [4.0, 0.0], [6.0, 0.0]])
    labels = np.array([0, 0, 1, 1])
    assert compute_dunn_index(X, labels) == pytest.approx(1.5)

    # All singleton clusters -> zero intra-cluster distance -> inf
    X_singletons = np.array([[0.0, 0.0], [3.0, 0.0]])
    assert compute_dunn_index(X_singletons, [0, 1]) == float("inf")

    with pytest.raises(ValueError, match="at least two clusters"):
        compute_dunn_index(X, [0, 0, 0, 0])


def test_standardise_and_evaluate_kmeans_schema_and_wcss():
    X = _sample_customers_df()[CUSTOMER_FEATURES].astype(float)
    scaler, X_scaled = standardise_features(X)
    assert X_scaled.shape == (6, len(CUSTOMER_FEATURES))
    assert np.allclose(X_scaled.mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(X_scaled.std(axis=0, ddof=0), 1.0, atol=1e-12)
    assert hasattr(scaler, "mean_")

    summary = evaluate_kmeans(X_scaled, k_values=[2, 3, 4])
    assert list(summary.columns) == ["k", "wcss", "dunn_index"]
    assert summary["k"].tolist() == [2, 3, 4]
    assert np.all(np.diff(summary["wcss"].to_numpy()) <= 1e-9)
    assert (summary["dunn_index"] > 0).all()


# ---------------------------------------------------------------------------
# Anomaly detection tests (scripts/partC_anomaly.py)
# ---------------------------------------------------------------------------


def test_score_predictions_exact_metrics_and_zero_division():
    y_true = np.array([1, 1, 0, 0, 0])
    preds = np.array([1, 0, 1, 0, 0])

    metrics = partc_anomaly.score_predictions(y_true, preds, "synthetic")
    assert metrics["method"] == "synthetic"
    assert metrics["flagged_count"] == 2
    assert metrics["true_positives"] == 1
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)

    empty_metrics = partc_anomaly.score_predictions(
        y_true, np.zeros_like(y_true), "none_flagged"
    )
    assert empty_metrics["flagged_count"] == 0
    assert empty_metrics["true_positives"] == 0
    assert empty_metrics["precision"] == 0.0
    assert empty_metrics["recall"] == 0.0
    assert empty_metrics["f1"] == 0.0


def test_load_data_rejects_duplicates_and_missing_truth_ids(tmp_path, monkeypatch):
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    truth_path = tmp_path / "truth.csv"

    monkeypatch.setattr(partc_anomaly, "TRAIN_PATH", train_path)
    monkeypatch.setattr(partc_anomaly, "TEST_PATH", test_path)
    monkeypatch.setattr(partc_anomaly, "TRUTH_PATH", truth_path)

    base_train = pd.DataFrame({"order_id": [1, 2], "order_value_inr": [400.0, 500.0]})
    dup_test = pd.DataFrame({"order_id": [2, 3], "order_value_inr": [450.0, 600.0]})
    base_train.to_csv(train_path, index=False)
    dup_test.to_csv(test_path, index=False)
    pd.DataFrame({"order_id": [1]}).to_csv(truth_path, index=False)

    with pytest.raises(ValueError, match="Duplicate order IDs"):
        partc_anomaly.load_data()

    # Valid disjoint train/test, but truth references unknown order_id=999
    pd.DataFrame({"order_id": [3, 4], "order_value_inr": [450.0, 600.0]}).to_csv(
        test_path, index=False
    )
    pd.DataFrame({"order_id": [999]}).to_csv(truth_path, index=False)
    with pytest.raises(ValueError, match="not found"):
        partc_anomaly.load_data()

    # Missing order_id column in anomaly truth CSV
    pd.DataFrame({"wrong_id": [1]}).to_csv(truth_path, index=False)
    with pytest.raises(ValueError, match="must contain order_id"):
        partc_anomaly.load_data()


def test_anomaly_main_isolated_smoke_detects_extreme_outlier(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    n_normal = 99
    normal_df = pd.DataFrame(
        {
            "order_id": np.arange(1, n_normal + 1),
            "items": rng.integers(1, 5, size=n_normal),
            "order_value_inr": rng.normal(500.0, 20.0, size=n_normal).round(2),
            "distance_km": rng.normal(3.5, 0.5, size=n_normal).round(2),
            "prep_time_min": rng.normal(18.0, 2.0, size=n_normal).round(2),
            "rider_load": rng.integers(1, 4, size=n_normal),
        }
    )
    outlier_row = pd.DataFrame(
        {
            "order_id": [100],
            "items": [15],
            "order_value_inr": [50000.0],
            "distance_km": [18.0],
            "prep_time_min": [55.0],
            "rider_load": [8],
        }
    )

    train_df = normal_df.iloc[:80].copy()
    test_df = pd.concat([normal_df.iloc[80:], outlier_row], ignore_index=True)
    truth_df = pd.DataFrame({"order_id": [100]})

    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    truth_path = tmp_path / "anomaly_truth.csv"
    report_dir = tmp_path / "reports"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    truth_df.to_csv(truth_path, index=False)

    monkeypatch.setattr(partc_anomaly, "TRAIN_PATH", train_path)
    monkeypatch.setattr(partc_anomaly, "TEST_PATH", test_path)
    monkeypatch.setattr(partc_anomaly, "TRUTH_PATH", truth_path)
    monkeypatch.setattr(partc_anomaly, "REPORT_DIR", report_dir)

    partc_anomaly.main()

    metrics_path = report_dir / "partC_anomaly_metrics.csv"
    sensitivity_path = report_dir / "partC_anomaly_sensitivity.csv"
    assert metrics_path.exists()
    assert sensitivity_path.exists()

    metrics_df = pd.read_csv(metrics_path)
    assert metrics_df["method"].tolist() == [
        "Z-score |z| > 3",
        "IQR (1.5 x IQR)",
        "Isolation Forest (0.01)",
    ]
    z_row = metrics_df.loc[metrics_df["method"] == "Z-score |z| > 3"].iloc[0]
    assert z_row["true_positives"] == 1
    assert z_row["recall"] == pytest.approx(1.0)

    sensitivity_df = pd.read_csv(sensitivity_path)
    assert len(sensitivity_df) == len(partc_anomaly.CONTAMINATION_LEVELS)


# ---------------------------------------------------------------------------
# Collaborative filtering tests (src/recommender.py)
# ---------------------------------------------------------------------------


def test_cf_fit_validation_rejects_invalid_inputs():
    cf = ItemBasedCollaborativeFilter()

    with pytest.raises(ValueError, match="Missing required columns"):
        cf.fit(pd.DataFrame({"user_id": [1], "restaurant_id": [10]}))

    with pytest.raises(ValueError, match="empty dataset"):
        cf.fit(pd.DataFrame(columns=["user_id", "restaurant_id", "rating"]))

    with pytest.raises(ValueError, match="Duplicate user-restaurant ratings"):
        cf.fit(
            pd.DataFrame(
                {
                    "user_id": [1, 1],
                    "restaurant_id": [10, 10],
                    "rating": [4.0, 5.0],
                }
            )
        )

    with pytest.raises(ValueError, match="Missing ratings"):
        cf.fit(
            pd.DataFrame(
                {
                    "user_id": [1, 2],
                    "restaurant_id": [10, 20],
                    "rating": [4.0, np.nan],
                }
            )
        )


def test_cf_predict_one_cold_start_unknown_item_and_neighbor_tie_breaking():
    # Centered ratings matrix:
    #   User 1 (mean=4.0): item 10 -> +1.0 (5.0), item 20 -> -1.0 (3.0), item 30 -> unrated
    #   User 2 (mean=4.0): item 10 -> +1, item 20 -> +1, item 30 -> +1, item 99 -> -3
    #   User 3 (mean=2.0): item 10 -> -1, item 20 -> -1, item 30 -> -1, item 99 -> +3
    # Thus sim(30, 10) == sim(30, 20) == 2/sqrt(6) > 0, while sim(30, 99) < 0.
    train_df = pd.DataFrame(
        [
            {"user_id": 1, "restaurant_id": 10, "rating": 5.0},
            {"user_id": 1, "restaurant_id": 20, "rating": 3.0},
            {"user_id": 2, "restaurant_id": 10, "rating": 5.0},
            {"user_id": 2, "restaurant_id": 20, "rating": 5.0},
            {"user_id": 2, "restaurant_id": 30, "rating": 5.0},
            {"user_id": 2, "restaurant_id": 99, "rating": 1.0},
            {"user_id": 3, "restaurant_id": 10, "rating": 1.0},
            {"user_id": 3, "restaurant_id": 20, "rating": 1.0},
            {"user_id": 3, "restaurant_id": 30, "rating": 1.0},
            {"user_id": 3, "restaurant_id": 99, "rating": 5.0},
        ]
    )

    cf_two = ItemBasedCollaborativeFilter(max_neighbors=2).fit(train_df)

    # Unseen user falls back to global mean (3.6)
    assert cf_two.predict_one(999, 10) == pytest.approx(float(train_df["rating"].mean()))
    # Known user + unseen restaurant falls back to user 1 mean (4.0)
    assert cf_two.predict_one(1, 888) == pytest.approx(4.0)
    # Weighted mean over tied positive neighbours 10 (+1.0) and 20 (-1.0) gives 4.0 + 0.0 = 4.0
    assert cf_two.predict_one(1, 30) == pytest.approx(4.0)

    # Negative-similarity and zero-overlap neighbours fall back to user 4's own rating mean:
    extra_df = pd.concat(
        [
            train_df,
            pd.DataFrame(
                [
                    {"user_id": 4, "restaurant_id": 99, "rating": 5.0},
                    {"user_id": 4, "restaurant_id": 50, "rating": 3.0},
                ]
            ),
        ],
        ignore_index=True,
    )
    cf_neg = ItemBasedCollaborativeFilter(max_neighbors=2).fit(extra_df)
    # User 4 mean = 4.0; item 99 is negatively correlated with 30, item 50 has 0 overlap with 30 -> user mean 4.0
    assert cf_neg.predict_one(4, 30) == pytest.approx(4.0)

    # Batch predict() preserves order
    batch = cf_two.predict(
        pd.DataFrame({"user_id": [1, 999, 1], "restaurant_id": [30, 10, 888]})
    )
    assert np.allclose(batch, [4.0, float(train_df["rating"].mean()), 4.0])

    # With max_neighbors=1, tie between sim(30, 10) and sim(30, 20) breaks by smaller restaurant_id (10 -> 5.0)
    cf_one = ItemBasedCollaborativeFilter(max_neighbors=1).fit(train_df)
    assert cf_one.predict_one(1, 30) == pytest.approx(5.0)


def test_cf_recommend_excludes_rated_history_and_breaks_ties():
    train_df = pd.DataFrame(
        [
            {"user_id": 1, "restaurant_id": 10, "rating": 5.0},
            {"user_id": 2, "restaurant_id": 20, "rating": 3.0},
            {"user_id": 2, "restaurant_id": 30, "rating": 4.0},
        ]
    )
    # User 99 has no training rows (cold start), but already rated item 20 in full history
    all_interactions = pd.concat(
        [
            train_df,
            pd.DataFrame([{"user_id": 99, "restaurant_id": 20, "rating": 5.0}]),
        ],
        ignore_index=True,
    )

    cf = ItemBasedCollaborativeFilter().fit(train_df)
    recs = cf.recommend(user_id=99, all_interactions=all_interactions, top_n=5)

    # Item 20 must be excluded; remaining items 10 and 30 tie at global_mean (4.0) and sort by restaurant_id
    assert [r["restaurant_id"] for r in recs] == [10, 30]
    assert all(r["predicted_rating"] == round(4.0, 6) for r in recs)


def test_calculate_sparsity_exact_ratio():
    interactions = pd.DataFrame(
        {
            "user_id": [1, 1, 2],
            "restaurant_id": [10, 20, 10],
            "rating": [4.0, 5.0, 3.0],
        }
    )
    summary = calculate_sparsity(interactions)
    assert summary == {
        "number_of_users": 2,
        "number_of_restaurants": 2,
        "observed_ratings": 3,
        "possible_ratings": 4,
        "sparsity": pytest.approx(0.25),
    }
