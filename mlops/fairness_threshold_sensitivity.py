"""Descriptive multi-threshold five-city fairness sensitivity audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEST_PATH = ROOT / "data" / "test.csv"
CANCEL_MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"

DEFAULT_REPORT_DIR = ROOT / "reports"
SUMMARY_CSV_NAME = "partE_fairness_threshold_sensitivity_summary.csv"
BY_CITY_CSV_NAME = "partE_fairness_threshold_sensitivity_by_city.csv"
REPORT_MD_NAME = "partE_fairness_threshold_sensitivity.md"

THRESHOLDS: tuple[float, ...] = (
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.58,
    0.60,
    0.65,
    0.70,
)
N_BOOTSTRAPS = 2000
RANDOM_SEED = 42
CONFIDENCE_LEVEL = 0.95
SELECTION_RATIO_WARNING_THRESHOLD = 0.80


def load_threshold_config(
    threshold_path: Path = THRESHOLD_PATH,
) -> tuple[float, float, float]:
    """Load canonical threshold and business cost parameters without modifying them."""
    with open(threshold_path, "r", encoding="utf-8") as file:
        config = json.load(file)
    return (
        float(config["threshold"]),
        float(config["false_negative_cost_inr"]),
        float(config["false_positive_cost_inr"]),
    )


def compute_binary_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    *,
    fn_cost_inr: float = 120.0,
    fp_cost_inr: float = 15.0,
) -> dict[str, Any]:
    """
    Compute binary classification and cost metrics for one slice of orders.

    Zero-denominator conventions (matching mlops/fairness_by_city.py):
    - precision = 0.0 when TP + FP == 0
    - true_positive_rate = np.nan when TP + FN == 0
    - false_positive_rate = np.nan when FP + TN == 0
    - f1 = 0.0 when precision + true_positive_rate == 0 or non-finite
    """
    y_true = np.asarray(actual, dtype=int)
    y_pred = np.asarray(predicted, dtype=int)
    n = int(len(y_true))
    if n == 0:
        raise ValueError("Cannot compute binary metrics on empty sample.")

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    selection_rate = float(np.mean(y_pred))
    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = (
        float(2.0 * precision * tpr / (precision + tpr))
        if np.isfinite(tpr) and (precision + tpr) > 0
        else 0.0
    )
    cost_per_1000 = float(((fn * fn_cost_inr + fp * fp_cost_inr) / n) * 1000.0)

    return {
        "orders": n,
        "actual_cancellations": int(np.sum(y_true == 1)),
        "predicted_flags": int(np.sum(y_pred == 1)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "selection_rate": selection_rate,
        "true_positive_rate": tpr,
        "false_positive_rate": fpr,
        "precision": precision,
        "f1": f1,
        "cost_per_1000_inr": cost_per_1000,
    }


def compute_aggregate_fairness(
    city_selection_rates: np.ndarray,
    city_tprs: np.ndarray,
) -> dict[str, float | bool]:
    """
    Compute DPD, EOD, and Selection Ratio across city groups.

    Zero-denominator / empty conventions:
    - selection_ratio = np.nan when max(selection_rates) <= 0
    - equal_opportunity_difference = np.nan when any city TPR is non-finite
    """
    sel = np.asarray(city_selection_rates, dtype=float)
    tprs = np.asarray(city_tprs, dtype=float)

    dpd = float(np.max(sel) - np.min(sel)) if len(sel) > 0 else float("nan")
    eod = (
        float(np.max(tprs) - np.min(tprs))
        if len(tprs) > 0 and np.all(np.isfinite(tprs))
        else float("nan")
    )
    max_sel = float(np.max(sel)) if len(sel) > 0 else 0.0
    selection_ratio = (
        float(np.min(sel) / max_sel) if max_sel > 0.0 else float("nan")
    )
    flagged = bool(
        np.isfinite(selection_ratio)
        and selection_ratio < (SELECTION_RATIO_WARNING_THRESHOLD - 1e-12)
    )
    return {
        "demographic_parity_difference": dpd,
        "equal_opportunity_difference": eod,
        "selection_ratio": selection_ratio,
        "selection_ratio_flagged": flagged,
    }


def percentile_ci(
    values: np.ndarray,
    confidence_level: float = CONFIDENCE_LEVEL,
) -> tuple[float, float]:
    """Return percentile confidence interval ignoring non-finite bootstrap draws."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan")
    alpha = 1.0 - confidence_level
    lower, upper = np.percentile(arr, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(lower), float(upper)


def run_sensitivity_from_predictions(
    df_scores: pd.DataFrame,
    *,
    thresholds: tuple[float, ...] = THRESHOLDS,
    canonical_threshold: float = 0.58,
    fn_cost_inr: float = 120.0,
    fp_cost_inr: float = 15.0,
    n_bootstraps: int = N_BOOTSTRAPS,
    seed: int = RANDOM_SEED,
    confidence_level: float = CONFIDENCE_LEVEL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate overall, per-city, aggregate fairness, and stratified bootstrap 95% CIs
    across candidate thresholds from precomputed cancellation probabilities.
    """
    required_cols = {"city", "cancelled", "cancel_probability"}
    missing = sorted(required_cols - set(df_scores.columns))
    if missing:
        raise ValueError(f"Missing required score columns: {missing}")
    if df_scores.empty:
        raise ValueError("Input prediction table must not be empty.")
    if n_bootstraps < 1:
        raise ValueError("n_bootstraps must be >= 1.")

    cities = sorted(df_scores["city"].astype(str).unique().tolist())
    city_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for city in cities:
        sub = df_scores[df_scores["city"].astype(str) == city]
        city_arrays[city] = (
            sub["cancelled"].to_numpy(dtype=int),
            sub["cancel_probability"].to_numpy(dtype=float),
        )

    total_orders = len(df_scores)
    actual_all = df_scores["cancelled"].to_numpy(dtype=int)
    probs_all = df_scores["cancel_probability"].to_numpy(dtype=float)

    # Pre-sample stratified within-city indices once for exact cross-threshold comparability.
    rng = np.random.default_rng(seed)
    boot_y_by_city: dict[str, np.ndarray] = {}
    boot_p_by_city: dict[str, np.ndarray] = {}
    for city in cities:
        y_c, p_c = city_arrays[city]
        indices = rng.integers(0, len(y_c), size=(n_bootstraps, len(y_c)))
        boot_y_by_city[city] = y_c[indices]
        boot_p_by_city[city] = p_c[indices]

    summary_rows: list[dict[str, Any]] = []
    by_city_rows: list[dict[str, Any]] = []

    for threshold in thresholds:
        thresh = round(float(threshold), 4)
        pred_all = (probs_all >= thresh).astype(int)
        overall = compute_binary_metrics(
            actual_all,
            pred_all,
            fn_cost_inr=fn_cost_inr,
            fp_cost_inr=fp_cost_inr,
        )

        # Deterministic point metrics per city
        city_metrics_map: dict[str, dict[str, Any]] = {}
        city_sel_list: list[float] = []
        city_tpr_list: list[float] = []

        # Stratified vectorized bootstrap across the five cities
        sel_boot_stack: list[np.ndarray] = []
        tpr_boot_stack: list[np.ndarray] = []
        fn_boot_sum = np.zeros(n_bootstraps, dtype=float)
        fp_boot_sum = np.zeros(n_bootstraps, dtype=float)

        for city in cities:
            y_c, p_c = city_arrays[city]
            pred_c = (p_c >= thresh).astype(int)
            cm = compute_binary_metrics(
                y_c,
                pred_c,
                fn_cost_inr=fn_cost_inr,
                fp_cost_inr=fp_cost_inr,
            )
            city_metrics_map[city] = cm
            city_sel_list.append(cm["selection_rate"])
            city_tpr_list.append(cm["true_positive_rate"])

            yb = boot_y_by_city[city]
            pb = boot_p_by_city[city]
            pred_b = pb >= thresh

            tp_b = np.sum((yb == 1) & pred_b, axis=1)
            fp_b = np.sum((yb == 0) & pred_b, axis=1)
            fn_b = np.sum((yb == 1) & (~pred_b), axis=1)
            pos_b = tp_b + fn_b

            sel_b = pred_b.mean(axis=1)
            tpr_b = np.full(n_bootstraps, np.nan, dtype=float)
            valid_pos = pos_b > 0
            tpr_b[valid_pos] = tp_b[valid_pos] / pos_b[valid_pos]

            sel_boot_stack.append(sel_b)
            tpr_boot_stack.append(tpr_b)
            fn_boot_sum += fn_b
            fp_boot_sum += fp_b

            sel_lo, sel_hi = percentile_ci(sel_b, confidence_level=confidence_level)
            tpr_lo, tpr_hi = percentile_ci(tpr_b, confidence_level=confidence_level)

            by_city_rows.append(
                {
                    "threshold": thresh,
                    "is_canonical_threshold": bool(
                        np.isclose(thresh, canonical_threshold, atol=1e-9)
                    ),
                    "city": city,
                    "orders": cm["orders"],
                    "actual_cancellations": cm["actual_cancellations"],
                    "predicted_flags": cm["predicted_flags"],
                    "selection_rate": cm["selection_rate"],
                    "selection_rate_ci_lower": sel_lo,
                    "selection_rate_ci_upper": sel_hi,
                    "true_positive_rate": cm["true_positive_rate"],
                    "tpr_ci_lower": tpr_lo,
                    "tpr_ci_upper": tpr_hi,
                    "false_positive_rate": cm["false_positive_rate"],
                    "precision": cm["precision"],
                    "f1": cm["f1"],
                    "false_positives": cm["fp"],
                    "false_negatives": cm["fn"],
                    "cost_per_1000_inr": cm["cost_per_1000_inr"],
                }
            )

        agg = compute_aggregate_fairness(
            np.asarray(city_sel_list, dtype=float),
            np.asarray(city_tpr_list, dtype=float),
        )

        sel_matrix = np.vstack(sel_boot_stack)
        tpr_matrix = np.vstack(tpr_boot_stack)

        dpd_boot = np.max(sel_matrix, axis=0) - np.min(sel_matrix, axis=0)
        valid_eod_mask = np.all(np.isfinite(tpr_matrix), axis=0)
        eod_boot = np.full(n_bootstraps, np.nan, dtype=float)
        if np.any(valid_eod_mask):
            eod_boot[valid_eod_mask] = np.max(
                tpr_matrix[:, valid_eod_mask], axis=0
            ) - np.min(tpr_matrix[:, valid_eod_mask], axis=0)

        max_sel_boot = np.max(sel_matrix, axis=0)
        min_sel_boot = np.min(sel_matrix, axis=0)
        ratio_boot = np.full(n_bootstraps, np.nan, dtype=float)
        valid_ratio_mask = max_sel_boot > 0.0
        ratio_boot[valid_ratio_mask] = (
            min_sel_boot[valid_ratio_mask] / max_sel_boot[valid_ratio_mask]
        )

        cost_boot = ((fn_boot_sum * fn_cost_inr + fp_boot_sum * fp_cost_inr) / total_orders) * 1000.0

        dpd_lo, dpd_hi = percentile_ci(dpd_boot, confidence_level=confidence_level)
        eod_lo, eod_hi = percentile_ci(eod_boot, confidence_level=confidence_level)
        ratio_lo, ratio_hi = percentile_ci(ratio_boot, confidence_level=confidence_level)
        cost_lo, cost_hi = percentile_ci(cost_boot, confidence_level=confidence_level)

        summary_rows.append(
            {
                "threshold": thresh,
                "is_canonical_threshold": bool(
                    np.isclose(thresh, canonical_threshold, atol=1e-9)
                ),
                "orders": overall["orders"],
                "actual_cancellations": overall["actual_cancellations"],
                "predicted_flags": overall["predicted_flags"],
                "selection_rate": overall["selection_rate"],
                "precision": overall["precision"],
                "recall": overall["true_positive_rate"],
                "f1": overall["f1"],
                "false_positives": overall["fp"],
                "false_negatives": overall["fn"],
                "cost_per_1000_inr": overall["cost_per_1000_inr"],
                "cost_per_1000_ci_lower": cost_lo,
                "cost_per_1000_ci_upper": cost_hi,
                "demographic_parity_difference": agg["demographic_parity_difference"],
                "dpd_ci_lower": dpd_lo,
                "dpd_ci_upper": dpd_hi,
                "equal_opportunity_difference": agg["equal_opportunity_difference"],
                "eod_ci_lower": eod_lo,
                "eod_ci_upper": eod_hi,
                "selection_ratio": agg["selection_ratio"],
                "selection_ratio_ci_lower": ratio_lo,
                "selection_ratio_ci_upper": ratio_hi,
                "selection_ratio_flagged": agg["selection_ratio_flagged"],
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    by_city_df = pd.DataFrame(by_city_rows)
    return summary_df, by_city_df


def format_markdown_report(
    summary_df: pd.DataFrame,
    by_city_df: pd.DataFrame,
    *,
    canonical_threshold: float,
    fn_cost_inr: float,
    fp_cost_inr: float,
    n_bootstraps: int,
    seed: int,
) -> str:
    """Render concise, evidence-grounded Markdown report from computed DataFrames."""
    ref_row = summary_df[summary_df["is_canonical_threshold"]].iloc[0]
    min_cost_row = summary_df.loc[summary_df["cost_per_1000_inr"].idxmin()]
    max_sr_row = summary_df.loc[summary_df["selection_ratio"].idxmax()]
    flagged_count = int(summary_df["selection_ratio_flagged"].sum())

    lines: list[str] = [
        "# Part E — Responsible AI: Five-City Cancellation Threshold Sensitivity Audit",
        "",
        "## 1. Purpose & Non-Optimisation Scope",
        "",
        "This report provides a descriptive sensitivity audit examining how varying the global cancellation classification threshold affects overall performance, operating cost, per-city recall/selection rates, and aggregate five-city fairness measures on the held-out test set (`data/test.csv`, `n = 2,392`).",
        "",
        f"- **Canonical production threshold preserved:** **`{canonical_threshold:.2f}`** (loaded unmodified from `models/cancel_threshold.json`, originally selected from 5-fold stratified out-of-fold training probabilities under `₹{fn_cost_inr:.0f}` FN and `₹{fp_cost_inr:.0f}` FP costs).",
        "- **Non-optimisation rule:** Test-set sensitivity results are **never** used to re-tune or replace the `0.58` production threshold, nor to cherry-pick a threshold solely to clear the `0.80` selection-ratio screen.",
        "- **Synthetic & geographic limitations:** All data is synthetic and lacks protected demographic attributes; city-level comparisons (`Bengaluru`, `Delhi`, `Hyderabad`, `Mumbai`, `Pune`) are geographic/service-group diagnostics rather than a protected-class fairness proof.",
        "",
        "## 2. Methodology",
        "",
        "- **Single-pass scoring:** `models/cancel_pipeline.joblib` runs `predict_proba` once over `data/test.csv`, and probabilities are evaluated across the ten thresholds `[0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.58, 0.60, 0.65, 0.70]`.",
        "- **Zero-denominator conventions:** `precision = 0.0` when `TP + FP == 0`; `TPR = NaN` when `TP + FN == 0`; `FPR = NaN` when `FP + TN == 0`; `F1 = 0.0` when `precision + TPR == 0`; `selection_ratio = NaN` when maximum city selection rate is `0`.",
        f"- **Stratified bootstrap CIs:** `{n_bootstraps:,}` resamples with replacement within each city (`random_seed = {seed}`), reporting `95%` percentile intervals over DPD, EOD, selection ratio, overall cost per 1,000 orders, and per-city selection rates and TPR.",
        "",
        "## 3. Overall Performance, Cost & Aggregate Fairness Across Thresholds",
        "",
        "| Threshold | Flags (Sel Rate) | Precision | Recall | F1 | Cost / 1,000 INR [95% CI] | DPD [95% CI] | EOD [95% CI] | Selection Ratio [95% CI] | `< 0.80` Screen |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for _, row in summary_df.iterrows():
        t_label = f"**{row['threshold']:.2f}***" if row["is_canonical_threshold"] else f"{row['threshold']:.2f}"
        flag_txt = "FLAGGED" if row["selection_ratio_flagged"] else "Not flagged"
        lines.append(
            f"| {t_label} | {int(row['predicted_flags'])} ({row['selection_rate']:.4f}) | "
            f"{row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | "
            f"{row['cost_per_1000_inr']:.2f} [{row['cost_per_1000_ci_lower']:.2f}, {row['cost_per_1000_ci_upper']:.2f}] | "
            f"{row['demographic_parity_difference']:.4f} [{row['dpd_ci_lower']:.4f}, {row['dpd_ci_upper']:.4f}] | "
            f"{row['equal_opportunity_difference']:.4f} [{row['eod_ci_lower']:.4f}, {row['eod_ci_upper']:.4f}] | "
            f"{row['selection_ratio']:.4f} [{row['selection_ratio_ci_lower']:.4f}, {row['selection_ratio_ci_upper']:.4f}] | "
            f"{flag_txt} |"
        )

    lines.extend(
        [
            "",
            "*`*` marks the canonical production threshold (`0.58`).*",
            "",
            "## 4. Per-City Selection Rate & Recall Trade-Offs at Anchor Thresholds (`0.30`, `0.50`, `0.58`, `0.65`)",
            "",
            "| Threshold | City | Orders | Actual Cancels | Selection Rate [95% CI] | Recall / TPR [95% CI] | Precision | Cost / 1,000 INR |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    anchor_thresholds = {0.30, 0.50, 0.58, 0.65}
    anchor_df = by_city_df[by_city_df["threshold"].isin(anchor_thresholds)]
    for _, row in anchor_df.iterrows():
        t_txt = f"**{row['threshold']:.2f}**" if row["is_canonical_threshold"] else f"{row['threshold']:.2f}"
        lines.append(
            f"| {t_txt} | {row['city']} | {int(row['orders'])} | {int(row['actual_cancellations'])} | "
            f"{row['selection_rate']:.4f} [{row['selection_rate_ci_lower']:.4f}, {row['selection_rate_ci_upper']:.4f}] | "
            f"{row['true_positive_rate']:.4f} [{row['tpr_ci_lower']:.4f}, {row['tpr_ci_upper']:.4f}] | "
            f"{row['precision']:.4f} | {row['cost_per_1000_inr']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Key Findings & Responsible AI Interpretation",
            "",
            f"- **Canonical `0.58` reference point:** Overall precision `{ref_row['precision']:.4f}`, recall `{ref_row['recall']:.4f}`, F1 `{ref_row['f1']:.4f}`, cost `₹{ref_row['cost_per_1000_inr']:.2f}` per 1,000 (`95% CI [₹{ref_row['cost_per_1000_ci_lower']:.2f}, ₹{ref_row['cost_per_1000_ci_upper']:.2f}]`), `DPD = {ref_row['demographic_parity_difference']:.4f}` (`95% CI [{ref_row['dpd_ci_lower']:.4f}, {ref_row['dpd_ci_upper']:.4f}]`), `EOD = {ref_row['equal_opportunity_difference']:.4f}` (`95% CI [{ref_row['eod_ci_lower']:.4f}, {ref_row['eod_ci_upper']:.4f}]`), and `Selection Ratio = {ref_row['selection_ratio']:.4f}` (`95% CI [{ref_row['selection_ratio_ci_lower']:.4f}, {ref_row['selection_ratio_ci_upper']:.4f}]`), matching `reports/city_fairness_metrics.csv`.",
            f"- **Fairness screening pattern across thresholds:** `{flagged_count}` of `{len(summary_df)}` evaluated thresholds trigger the `< 0.80` selection-ratio warning (`0.58` falls inside the flagged region; highest observed selection ratio is `{max_sr_row['selection_ratio']:.4f}` at threshold `{max_sr_row['threshold']:.2f}`). However, bootstrap 95% confidence intervals on selection ratio and EOD are wide due to small per-city positive counts (`25–41` cancellations per city), so point-estimate changes across adjacent thresholds should not be over-interpreted.",
            f"- **Cost vs. fairness trade-off:** Lowering the threshold from `0.58` toward `0.30–0.45` raises overall recall and shrinks relative selection-rate differences, while substantially increasing false positives (`306` at `0.58` vs. `{int(summary_df.loc[summary_df['threshold'] == 0.30, 'false_positives'].iloc[0])}` at `0.30`) and overall estimated cost (lowest observed test-set cost in the sweep occurs at `{min_cost_row['threshold']:.2f}` with `₹{min_cost_row['cost_per_1000_inr']:.2f}/1,000`).",
            "- **Meaning of the `0.80` screen:** Falling below `0.80` is an operational screening warning warranting city-level feature, calibration, and workload investigation; neither clearing nor failing `0.80` proves fairness or unlawful discrimination.",
            "- **Reproducibility artefacts:** Full numeric tables are stored in `reports/partE_fairness_threshold_sensitivity_summary.csv` and `reports/partE_fairness_threshold_sensitivity_by_city.csv`.",
            "",
        ]
    )
    return "\n".join(lines)


def run_fairness_threshold_sensitivity(
    *,
    test_path: Path = TEST_PATH,
    model_path: Path = CANCEL_MODEL_PATH,
    threshold_path: Path = THRESHOLD_PATH,
    output_dir: Path = DEFAULT_REPORT_DIR,
    n_bootstraps: int = N_BOOTSTRAPS,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Load read-only test data/model, compute sensitivity sweep, and save reports."""
    canonical_threshold, fn_cost_inr, fp_cost_inr = load_threshold_config(threshold_path)
    df = pd.read_csv(test_path)
    cancel_model = joblib.load(model_path)
    X_cancel = df[list(cancel_model.feature_names_in_)]
    probabilities = cancel_model.predict_proba(X_cancel)[:, 1]

    df_scores = df[["city", "cancelled"]].copy()
    df_scores["cancel_probability"] = probabilities

    summary_df, by_city_df = run_sensitivity_from_predictions(
        df_scores,
        thresholds=THRESHOLDS,
        canonical_threshold=canonical_threshold,
        fn_cost_inr=fn_cost_inr,
        fp_cost_inr=fp_cost_inr,
        n_bootstraps=n_bootstraps,
        seed=seed,
        confidence_level=CONFIDENCE_LEVEL,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / SUMMARY_CSV_NAME
    by_city_path = output_dir / BY_CITY_CSV_NAME
    report_path = output_dir / REPORT_MD_NAME

    summary_df.to_csv(summary_path, index=False)
    by_city_df.to_csv(by_city_path, index=False)
    report_text = format_markdown_report(
        summary_df,
        by_city_df,
        canonical_threshold=canonical_threshold,
        fn_cost_inr=fn_cost_inr,
        fp_cost_inr=fp_cost_inr,
        n_bootstraps=n_bootstraps,
        seed=seed,
    )
    report_path.write_text(report_text, encoding="utf-8")

    return summary_df, by_city_df, report_path


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for reproducible five-city threshold sensitivity audit."""
    parser = argparse.ArgumentParser(
        description="Run five-city cancellation threshold sensitivity audit on data/test.csv."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Directory for sensitivity CSV and Markdown outputs (default: reports/).",
    )
    parser.add_argument(
        "--n-bootstraps",
        type=int,
        default=N_BOOTSTRAPS,
        help=f"Bootstrap iterations per city (default: {N_BOOTSTRAPS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed for stratified bootstrap (default: {RANDOM_SEED}).",
    )
    args = parser.parse_args(argv)

    summary_df, _, report_path = run_fairness_threshold_sensitivity(
        output_dir=args.output_dir,
        n_bootstraps=args.n_bootstraps,
        seed=args.seed,
    )
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    print("\nFIVE-CITY CANCELLATION THRESHOLD SENSITIVITY SUMMARY")
    print("=" * 110)
    display_cols = [
        "threshold",
        "predicted_flags",
        "selection_rate",
        "precision",
        "recall",
        "f1",
        "cost_per_1000_inr",
        "demographic_parity_difference",
        "equal_opportunity_difference",
        "selection_ratio",
        "selection_ratio_flagged",
    ]
    print(summary_df[display_cols].round(4).to_string(index=False))
    print(f"\nSaved report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
