
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
CURRENT_PATH = PROJECT_ROOT / "data" / "test.csv"

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_PATH = REPORT_DIR / "partE_drift_report.md"
RESULTS_PATH = REPORT_DIR / "partE_drift_results.csv"

# All six required numeric variables.
NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

# Weather is specifically required for categorical PSI.
CATEGORICAL_FEATURES = ["weather"]

MIN_SAMPLE_SIZE = 100
KS_ALPHA = 0.05
PSI_EPSILON = 1e-6
SHIFT_SEED = 42
SHIFT_DISTANCE_KM = 4.0
SHIFT_WEATHER_SHARE = 0.25


# =========================================================
# DATA LOADING AND VALIDATION
# =========================================================

def load_data(path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    return pd.read_csv(path)


def validate_columns(reference, current):
    required = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    for feature in required:
        if feature not in reference.columns:
            raise ValueError(
                f"'{feature}' missing from reference training data."
            )

        if feature not in current.columns:
            raise ValueError(
                f"'{feature}' missing from comparison data."
            )


# =========================================================
# DATA NORMALISATION
# =========================================================

def numeric_values(series):
    return (
        pd.to_numeric(series, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .to_numpy(dtype=float)
    )


def normalise_weather(series):
    return (
        series.fillna("__MISSING__")
        .astype(str)
        .str.strip()
        .str.lower()
        .replace("", "__MISSING__")
    )


# =========================================================
# KOLMOGOROV-SMIRNOV TEST
# =========================================================

def calculate_ks(reference, current):
    reference = numeric_values(reference)
    current = numeric_values(current)

    if len(reference) == 0 or len(current) == 0:
        return None, None

    result = ks_2samp(
        reference,
        current,
        alternative="two-sided",
        method="auto",
    )

    return (
        float(result.statistic),
        float(result.pvalue),
    )


# =========================================================
# POPULATION STABILITY INDEX
# =========================================================

def calculate_psi(reference_dist, current_dist):
    reference_dist = np.asarray(reference_dist, dtype=float)
    current_dist = np.asarray(current_dist, dtype=float)

    if len(reference_dist) != len(current_dist):
        raise ValueError(
            "Reference and current PSI distributions "
            "must have equal lengths."
        )

    reference_dist = reference_dist + PSI_EPSILON
    current_dist = current_dist + PSI_EPSILON

    reference_dist /= reference_dist.sum()
    current_dist /= current_dist.sum()

    return float(
        np.sum(
            (current_dist - reference_dist)
            * np.log(current_dist / reference_dist)
        )
    )


# =========================================================
# NUMERIC PSI USING REFERENCE DECILE BINS
# =========================================================

def numeric_psi(reference, current):
    reference = numeric_values(reference)
    current = numeric_values(current)

    if len(reference) == 0 or len(current) == 0:
        return None, 0

    # Calculate decile boundaries from reference data only.
    quantiles = np.quantile(
        reference,
        np.linspace(0, 1, 11),
    )

    # Remove duplicate edges before histogram calculation.
    edges = np.unique(quantiles)

    actual_bins = len(edges) - 1

    if actual_bins < 1:
        return None, actual_bins

    edges[0] = -np.inf
    edges[-1] = np.inf

    reference_counts, _ = np.histogram(
        reference,
        bins=edges,
    )

    current_counts, _ = np.histogram(
        current,
        bins=edges,
    )

    reference_dist = reference_counts / len(reference)
    current_dist = current_counts / len(current)

    psi = calculate_psi(
        reference_dist,
        current_dist,
    )

    return psi, actual_bins


# =========================================================
# WEATHER PSI
# =========================================================

def categorical_psi(reference, current):
    reference = normalise_weather(reference)
    current = normalise_weather(current)

    if len(reference) == 0 or len(current) == 0:
        return None, 0

    # Reference categories define the comparison buckets.
    categories = sorted(reference.unique().tolist())

    reference_mapped = reference.where(
        reference.isin(categories),
        "__OTHER__",
    )

    current_mapped = current.where(
        current.isin(categories),
        "__OTHER__",
    )

    categories.append("__OTHER__")

    reference_dist = (
        reference_mapped.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
        .to_numpy()
    )

    current_dist = (
        current_mapped.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
        .to_numpy()
    )

    psi = calculate_psi(
        reference_dist,
        current_dist,
    )

    return psi, len(categories)


# =========================================================
# DELIBERATELY SHIFTED DATASET
# =========================================================

def create_shifted_dataset(current):
    shifted = current.copy(deep=True)

    # Shift delivery distance by +4 km.
    shifted["distance_km"] = (
        pd.to_numeric(
            shifted["distance_km"],
            errors="coerce",
        ) + SHIFT_DISTANCE_KM
    )

    # Normalise weather, preserving missing values as a category.
    shifted["weather"] = normalise_weather(
        shifted["weather"]
    )

    total_rows = len(shifted)

    # Round 25% to the nearest whole row.
    target_heavy_rain = int(
        np.floor(total_rows * SHIFT_WEATHER_SHARE + 0.5)
    )

    existing_heavy_rain = int(
        (shifted["weather"] == "heavy_rain").sum()
    )

    if existing_heavy_rain > target_heavy_rain:
        raise ValueError(
            "The existing heavy_rain count already exceeds "
            "the required 25% target. Cannot achieve the "
            "target by relabelling other weather categories."
        )

    additional_required = (
        target_heavy_rain - existing_heavy_rain
    )

    # All non-heavy-rain categories are eligible.
    # This includes missing weather values.
    candidates = shifted.index[
        shifted["weather"] != "heavy_rain"
    ]

    if additional_required > len(candidates):
        raise ValueError(
            "Not enough non-heavy-rain rows to create "
            "the required weather shift."
        )

    selected_indices = (
        pd.Series(candidates)
        .sample(
            n=additional_required,
            random_state=SHIFT_SEED,
        )
        .tolist()
    )

    shifted.loc[
        selected_indices,
        "weather",
    ] = "heavy_rain"

    actual_share = (
        shifted["weather"].eq("heavy_rain").mean()
    )

    if int(shifted["weather"].eq("heavy_rain").sum()) != target_heavy_rain:
        raise RuntimeError(
            "Weather shift did not produce the exact target count."
        )

    return shifted, target_heavy_rain, actual_share


# =========================================================
# INTERPRETATION
# =========================================================

def interpret_psi(psi, sample_size):
    if sample_size < MIN_SAMPLE_SIZE:
        return "INSUFFICIENT_DATA"

    if psi is None:
        return "NOT_COMPUTED"

    if psi < 0.10:
        return "STABLE"

    if psi < 0.20:
        return "MODERATE_DRIFT"

    return "SIGNIFICANT_DRIFT"


def interpret_ks(p_value, sample_size):
    if sample_size < MIN_SAMPLE_SIZE:
        return "INSUFFICIENT_DATA"

    if p_value is None:
        return "NOT_COMPUTED"

    if p_value < KS_ALPHA:
        return "DISTRIBUTION_DIFFERENCE_DETECTED"

    return "NO_SIGNIFICANT_DIFFERENCE_DETECTED"


# =========================================================
# RUN ONE COMPARISON
# =========================================================

def evaluate_comparison(
    reference,
    current,
    comparison_name,
):
    results = []

    for feature in NUMERIC_FEATURES:
        ks_stat, ks_p = calculate_ks(
            reference[feature],
            current[feature],
        )

        psi, bins = numeric_psi(
            reference[feature],
            current[feature],
        )

        reference_n = len(numeric_values(reference[feature]))
        current_n = len(numeric_values(current[feature]))

        results.append({
            "comparison": comparison_name,
            "feature": feature,
            "feature_type": "numeric",
            "reference_n": reference_n,
            "current_n": current_n,
            "ks_statistic": ks_stat,
            "ks_p_value": ks_p,
            "ks_status": interpret_ks(
                ks_p,
                min(reference_n, current_n),
            ),
            "psi": psi,
            "psi_bins_or_categories": bins,
            "psi_status": interpret_psi(
                psi,
                min(reference_n, current_n),
            ),
        })

    for feature in CATEGORICAL_FEATURES:
        psi, category_count = categorical_psi(
            reference[feature],
            current[feature],
        )

        current_n = len(current[feature])

        results.append({
            "comparison": comparison_name,
            "feature": feature,
            "feature_type": "categorical",
            "reference_n": len(reference),
            "current_n": current_n,
            "ks_statistic": None,
            "ks_p_value": None,
            "ks_status": "NOT_APPLICABLE",
            "psi": psi,
            "psi_bins_or_categories": category_count,
            "psi_status": interpret_psi(
                psi,
                min(len(reference), len(current)),
            ),
        })

    return results


# =========================================================
# REPORT FORMATTING
# =========================================================

def format_value(value, digits=6):
    if value is None or pd.isna(value):
        return "N/A"

    return f"{value:.{digits}f}"


def build_markdown_table(results):
    lines = [
        "| Feature | Type | KS statistic | KS p-value | PSI | Actual PSI bins/categories | PSI status |",
        "|---|---|---:|---:|---:|---:|---|",
    ]

    for row in results:
        lines.append(
            f"| {row['feature']} "
            f"| {row['feature_type']} "
            f"| {format_value(row['ks_statistic'])} "
            f"| {format_value(row['ks_p_value'])} "
            f"| {format_value(row['psi'])} "
            f"| {row['psi_bins_or_categories']} "
            f"| {row['psi_status']} |"
        )

    return lines


# =========================================================
# MAIN EXECUTION
# =========================================================

def run_drift_detection():
    reference = load_data(TRAIN_PATH)
    current = load_data(CURRENT_PATH)

    validate_columns(reference, current)

    shifted, target_count, shifted_share = (
        create_shifted_dataset(current)
    )

    baseline_results = evaluate_comparison(
        reference,
        current,
        "baseline_train_vs_test",
    )

    shifted_results = evaluate_comparison(
        reference,
        shifted,
        "shifted_train_vs_test",
    )

    all_results = baseline_results + shifted_results

    results_df = pd.DataFrame(all_results)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        RESULTS_PATH,
        index=False,
    )

    # -----------------------------------------------------
    # PRINT RESULTS
    # -----------------------------------------------------

    print("\n" + "=" * 90)
    print("          ZOMATO ORDER INTELLIGENCE - DRIFT DETECTION")
    print("=" * 90)

    print(f"\nReference dataset: {TRAIN_PATH.name}")
    print(f"Comparison dataset: {CURRENT_PATH.name}")
    print(f"Reference rows: {len(reference)}")
    print(f"Comparison rows: {len(current)}")

    print("\nBASELINE: TRAINING VS TEST")
    print("-" * 90)

    print(
        f"{'Feature':<20} {'KS stat':<12} "
        f"{'KS p-value':<14} {'PSI':<12} {'PSI status'}"
    )

    for row in baseline_results:
        print(
            f"{row['feature']:<20} "
            f"{format_value(row['ks_statistic']):<12} "
            f"{format_value(row['ks_p_value']):<14} "
            f"{format_value(row['psi']):<12} "
            f"{row['psi_status']}"
        )

    print("\nDELIBERATELY SHIFTED: TRAINING VS SHIFTED TEST")
    print("-" * 90)

    for row in shifted_results:
        print(
            f"{row['feature']:<20} "
            f"{format_value(row['ks_statistic']):<12} "
            f"{format_value(row['ks_p_value']):<14} "
            f"{format_value(row['psi']):<12} "
            f"{row['psi_status']}"
        )

    print("\nSHIFT VERIFICATION")
    print("-" * 90)
    print(f"Distance shift: +{SHIFT_DISTANCE_KM} km")
    print(f"Weather target: {target_count}/{len(shifted)} rows")
    print(f"Actual heavy_rain share: {shifted_share:.4%}")
    print(f"Random seed: {SHIFT_SEED}")

    # -----------------------------------------------------
    # SAVE MARKDOWN REPORT
    # -----------------------------------------------------

    lines = [
        "# Part E - Data Drift Detection",
        "",
        "## Dataset configuration",
        "",
        f"- Reference dataset: `{TRAIN_PATH.name}`",
        f"- Comparison dataset: `{CURRENT_PATH.name}`",
        f"- Reference rows: {len(reference)}",
        f"- Test rows: {len(current)}",
        "- Data source: synthetic project datasets.",
        "- This is an offline comparison, not live production monitoring.",
        "",
        "## Methods",
        "",
        "- Numeric variables: two-sided KS two-sample test and PSI.",
        "- KS significance level: 0.05.",
        "- Numeric PSI uses reference-data decile boundaries.",
        "- Duplicate quantile boundaries are removed before binning.",
        "- Weather: categorical PSI using reference categories and an OTHER bucket.",
        "- Missing weather values are represented by a separate category.",
        "- Minimum sample size for interpretation: 100 observations.",
        "- PSI below 0.10: stable.",
        "- PSI from 0.10 to below 0.20: moderate drift.",
        "- PSI at or above 0.20: significant drift.",
        "",
        "## Required numeric variables",
        "",
        "`items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `promo_used`.",
        "",
        "`prep_time_min` and `rider_load` are monitored as operational input variables. Monitoring them does not automatically make them approved model features; feature eligibility must follow the project's leakage review.",
        "",
        "## Comparison 1: Baseline training vs test",
        "",
    ]

    lines.extend(build_markdown_table(baseline_results))

    lines.extend([
        "",
        "## Comparison 2: Deliberately shifted test dataset",
        "",
        f"- Distance increased by {SHIFT_DISTANCE_KM} km for every row with a valid distance.",
        f"- Weather target: {target_count} heavy_rain rows out of {len(shifted)}.",
        f"- Actual heavy_rain proportion: {shifted_share:.4%}.",
        f"- Other weather categories, including missing values, were eligible for relabelling.",
        f"- Random seed: {SHIFT_SEED}.",
        "",
    ])

    lines.extend(build_markdown_table(shifted_results))

    lines.extend([
        "",
        "## Actual PSI bin counts",
        "",
        "The numeric PSI bin count is calculated after duplicate quantile edges are removed. It can be lower than ten when reference values contain repeated values.",
        "",
        "| Comparison | Feature | Actual bins/categories |",
        "|---|---|---:|",
    ])

    for row in all_results:
        lines.append(
            f"| {row['comparison']} "
            f"| {row['feature']} "
            f"| {row['psi_bins_or_categories']} |"
        )

    lines.extend([
        "",
        "## Retraining and investigation policy",
        "",
        "1. PSI below 0.10: continue monitoring; no drift-triggered retraining.",
        "2. PSI from 0.10 to below 0.20: investigate the feature and monitor subsequent batches.",
        "3. PSI at or above 0.20: trigger a data-quality and model-performance investigation.",
        "4. A KS p-value below 0.05 is evidence of a distribution difference, not an automatic retraining instruction.",
        "5. Retraining should occur only after confirming material and persistent drift, checking data quality and leakage, obtaining suitable new labelled data, and validating the candidate model against the existing model.",
        "6. Do not deploy a retrained model unless it passes the project's release gates and responsible-AI checks.",
        "",
        "## Limitations",
        "",
        "- The comparison uses synthetic training and test datasets.",
        "- The deliberately shifted dataset is an in-memory copy; the original test CSV is not modified.",
        "- Privacy-safe API logs do not contain raw request features, so this workflow does not measure live traffic drift.",
        "- Statistical significance does not necessarily imply operationally meaningful drift.",
        "- Drift alone does not prove that model performance has degraded.",
        "",
        "## Output files",
        "",
        f"- Results CSV: `{RESULTS_PATH.relative_to(PROJECT_ROOT)}`",
        f"- Report: `{REPORT_PATH.relative_to(PROJECT_ROOT)}`",
    ])

    REPORT_PATH.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 90)
    print(f"CSV saved: {RESULTS_PATH}")
    print(f"Report saved: {REPORT_PATH}")
    print("RESULT: BASELINE AND SHIFTED DRIFT ANALYSIS COMPLETED")
    print("=" * 90)


if __name__ == "__main__":
    run_drift_detection()
