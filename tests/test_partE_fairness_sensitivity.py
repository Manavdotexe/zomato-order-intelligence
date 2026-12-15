import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from mlops.fairness_threshold_sensitivity import (
    N_BOOTSTRAPS,
    RANDOM_SEED,
    THRESHOLDS,
    compute_aggregate_fairness,
    compute_binary_metrics,
    load_threshold_config,
    percentile_ci,
    run_fairness_threshold_sensitivity,
    run_sensitivity_from_predictions,
)

ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = ROOT / "data" / "test.csv"
CANCEL_MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
LEGACY_FAIRNESS_CSV = ROOT / "reports" / "city_fairness_metrics.csv"

SUMMARY_CSV = ROOT / "reports" / "partE_fairness_threshold_sensitivity_summary.csv"
BY_CITY_CSV = ROOT / "reports" / "partE_fairness_threshold_sensitivity_by_city.csv"
REPORT_MD = ROOT / "reports" / "partE_fairness_threshold_sensitivity.md"


def test_compute_binary_metrics_and_costs():
    # 6 samples: TP=2, FP=1, FN=1, TN=2
    actual = np.array([1, 1, 1, 0, 0, 0])
    predicted = np.array([1, 1, 0, 1, 0, 0])

    metrics = compute_binary_metrics(actual, predicted, fn_cost_inr=120.0, fp_cost_inr=15.0)

    assert metrics["orders"] == 6
    assert metrics["actual_cancellations"] == 3
    assert metrics["predicted_flags"] == 3
    assert metrics["tp"] == 2
    assert metrics["fp"] == 1
    assert metrics["tn"] == 2
    assert metrics["fn"] == 1
    assert np.isclose(metrics["selection_rate"], 0.5)
    assert np.isclose(metrics["true_positive_rate"], 2 / 3)
    assert np.isclose(metrics["false_positive_rate"], 1 / 3)
    assert np.isclose(metrics["precision"], 2 / 3)
    assert np.isclose(metrics["f1"], 2 / 3)
    expected_cost = ((1 * 120.0 + 1 * 15.0) / 6.0) * 1000.0
    assert np.isclose(metrics["cost_per_1000_inr"], expected_cost)


def test_zero_denominator_handling():
    # No predicted flags and no actual positives -> precision=0.0, tpr=nan, f1=0.0
    actual_no_pos = np.array([0, 0, 0])
    pred_none = np.array([0, 0, 0])
    m1 = compute_binary_metrics(actual_no_pos, pred_none)
    assert m1["precision"] == 0.0
    assert np.isnan(m1["true_positive_rate"])
    assert m1["false_positive_rate"] == 0.0
    assert m1["f1"] == 0.0

    # All actual positives -> fpr=nan
    actual_all_pos = np.array([1, 1])
    pred_one = np.array([1, 0])
    m2 = compute_binary_metrics(actual_all_pos, pred_one)
    assert np.isnan(m2["false_positive_rate"])
    assert np.isclose(m2["true_positive_rate"], 0.5)

    # Zero selection rates everywhere -> selection_ratio=nan, not flagged
    agg_zero = compute_aggregate_fairness(np.array([0.0, 0.0]), np.array([0.0, 0.0]))
    assert agg_zero["demographic_parity_difference"] == 0.0
    assert agg_zero["equal_opportunity_difference"] == 0.0
    assert np.isnan(agg_zero["selection_ratio"])
    assert agg_zero["selection_ratio_flagged"] is False

    # Missing city TPR -> EOD=nan
    agg_nan_tpr = compute_aggregate_fairness(np.array([0.1, 0.2]), np.array([0.5, np.nan]))
    assert np.isnan(agg_nan_tpr["equal_opportunity_difference"])
    assert np.isclose(agg_nan_tpr["selection_ratio"], 0.5)
    assert agg_nan_tpr["selection_ratio_flagged"] is True


def test_aggregate_fairness_and_flagging_boundary():
    # Below 0.80 -> flagged; at 0.80 -> not flagged
    below = compute_aggregate_fairness(np.array([0.159, 0.200]), np.array([0.40, 0.60]))
    assert np.isclose(below["demographic_parity_difference"], 0.041)
    assert np.isclose(below["equal_opportunity_difference"], 0.20)
    assert np.isclose(below["selection_ratio"], 0.795)
    assert below["selection_ratio_flagged"] is True

    at_limit = compute_aggregate_fairness(np.array([0.160, 0.200]), np.array([0.50, 0.50]))
    assert np.isclose(at_limit["selection_ratio"], 0.80)
    assert at_limit["selection_ratio_flagged"] is False


def test_deterministic_bootstrap_with_seed_42():
    rng = np.random.default_rng(7)
    rows = []
    for city in ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]:
        probs = rng.uniform(0.05, 0.85, size=60)
        y = (probs + rng.normal(0.0, 0.2, size=60) > 0.55).astype(int)
        for yi, pi in zip(y, probs):
            rows.append({"city": city, "cancelled": int(yi), "cancel_probability": float(pi)})
    df_scores = pd.DataFrame(rows)

    s1, c1 = run_sensitivity_from_predictions(
        df_scores, thresholds=(0.30, 0.58), n_bootstraps=200, seed=RANDOM_SEED
    )
    s2, c2 = run_sensitivity_from_predictions(
        df_scores, thresholds=(0.30, 0.58), n_bootstraps=200, seed=RANDOM_SEED
    )

    pd.testing.assert_frame_equal(s1, s2)
    pd.testing.assert_frame_equal(c1, c2)

    for _, row in s1.iterrows():
        assert row["dpd_ci_lower"] <= row["demographic_parity_difference"] <= row["dpd_ci_upper"]
        assert row["selection_ratio_ci_lower"] <= row["selection_ratio"] <= row["selection_ratio_ci_upper"]
        assert row["cost_per_1000_ci_lower"] <= row["cost_per_1000_inr"] <= row["cost_per_1000_ci_upper"]

    lo, hi = percentile_ci(np.array([1.0, 2.0, np.nan, 3.0]))
    assert lo <= hi


def test_generated_csv_schemas_cities_and_thresholds():
    assert SUMMARY_CSV.exists()
    assert BY_CITY_CSV.exists()
    assert REPORT_MD.exists()

    summary_df = pd.read_csv(SUMMARY_CSV)
    by_city_df = pd.read_csv(BY_CITY_CSV)

    assert len(summary_df) == len(THRESHOLDS) == 10
    assert list(summary_df["threshold"].round(2)) == [round(t, 2) for t in THRESHOLDS]
    assert int(summary_df["is_canonical_threshold"].sum()) == 1
    assert float(summary_df.loc[summary_df["is_canonical_threshold"], "threshold"].iloc[0]) == 0.58

    expected_cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
    assert len(by_city_df) == len(THRESHOLDS) * len(expected_cities) == 50
    assert sorted(by_city_df["city"].unique().tolist()) == expected_cities
    for _, grp in by_city_df.groupby("threshold"):
        assert sorted(grp["city"].tolist()) == expected_cities
        assert int(grp["orders"].sum()) == 2392
        assert int(grp["actual_cancellations"].sum()) == 157


def test_058_parity_independently_and_against_existing_csv():
    summary_df = pd.read_csv(SUMMARY_CSV)
    by_city_df = pd.read_csv(BY_CITY_CSV)
    legacy_df = pd.read_csv(LEGACY_FAIRNESS_CSV).sort_values("city").reset_index(drop=True)

    # 1. Independent calculation directly from test.csv + saved pipeline at 0.58
    test_df = pd.read_csv(TEST_PATH)
    cancel_model = joblib.load(CANCEL_MODEL_PATH)
    probs = cancel_model.predict_proba(test_df[list(cancel_model.feature_names_in_)])[:, 1]
    preds = (probs >= 0.58).astype(int)

    overall_indep = compute_binary_metrics(test_df["cancelled"].to_numpy(dtype=int), preds)
    row_058 = summary_df[np.isclose(summary_df["threshold"], 0.58, atol=1e-9)].iloc[0]

    assert int(row_058["orders"]) == overall_indep["orders"]
    assert int(row_058["predicted_flags"]) == overall_indep["predicted_flags"]
    assert int(row_058["false_positives"]) == overall_indep["fp"]
    assert int(row_058["false_negatives"]) == overall_indep["fn"]
    assert np.isclose(row_058["precision"], overall_indep["precision"], rtol=0, atol=1e-12)
    assert np.isclose(row_058["recall"], overall_indep["true_positive_rate"], rtol=0, atol=1e-12)
    assert np.isclose(row_058["cost_per_1000_inr"], overall_indep["cost_per_1000_inr"], rtol=0, atol=1e-12)

    # 2. Parity against existing city_fairness_metrics.csv (stores unrounded float64 CSV text)
    city_058 = (
        by_city_df[np.isclose(by_city_df["threshold"], 0.58, atol=1e-9)]
        .sort_values("city")
        .reset_index(drop=True)
    )
    assert list(city_058["city"]) == list(legacy_df["city"])
    for col in [
        "orders",
        "actual_cancellations",
        "predicted_flags",
        "selection_rate",
        "true_positive_rate",
        "false_positive_rate",
        "precision",
        "f1",
        "false_positives",
        "false_negatives",
        "cost_per_1000_inr",
    ]:
        assert np.allclose(city_058[col].to_numpy(dtype=float), legacy_df[col].to_numpy(dtype=float), rtol=1e-12, atol=1e-12)

    legacy_sel = legacy_df["selection_rate"].to_numpy(dtype=float)
    legacy_tpr = legacy_df["true_positive_rate"].to_numpy(dtype=float)
    assert np.isclose(row_058["demographic_parity_difference"], legacy_sel.max() - legacy_sel.min(), rtol=1e-12, atol=1e-12)
    assert np.isclose(row_058["equal_opportunity_difference"], legacy_tpr.max() - legacy_tpr.min(), rtol=1e-12, atol=1e-12)
    assert np.isclose(row_058["selection_ratio"], legacy_sel.min() / legacy_sel.max(), rtol=1e-12, atol=1e-12)
    assert bool(row_058["selection_ratio_flagged"]) is True


def test_production_threshold_and_artifacts_unchanged(tmp_path):
    pre_hashes = {
        p: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [THRESHOLD_PATH, CANCEL_MODEL_PATH, TEST_PATH, LEGACY_FAIRNESS_CSV]
    }
    threshold, fn_cost, fp_cost = load_threshold_config(THRESHOLD_PATH)
    assert threshold == 0.58
    assert fn_cost == 120.0
    assert fp_cost == 15.0

    # Running into tmp_path leaves canonical artifacts completely untouched
    summary_tmp, by_city_tmp, report_tmp = run_fairness_threshold_sensitivity(
        output_dir=tmp_path,
        n_bootstraps=N_BOOTSTRAPS,
        seed=RANDOM_SEED,
    )
    assert report_tmp.exists()
    assert len(summary_tmp) == 10
    assert len(by_city_tmp) == 50

    for p, expected_hash in pre_hashes.items():
        assert hashlib.sha256(p.read_bytes()).hexdigest() == expected_hash

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        assert json.load(file)["threshold"] == 0.58
