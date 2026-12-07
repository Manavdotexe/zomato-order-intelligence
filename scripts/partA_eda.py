
import numpy as np
import pandas as pd
from pathlib import Path

# =========================================================
# STEP 1: LOAD TRAINING DATA
# =========================================================

df = pd.read_csv("data/train_enriched.csv")

print("Training dataset shape:", df.shape)

# =========================================================
# STEP 2: SKEWNESS ANALYSIS
# =========================================================

skewness_results = []

for column in ["delivery_time_min", "order_value_inr"]:

    original_skew = df[column].skew()

    log_values = np.log1p(df[column])
    log_skew = log_values.skew()

    skewness_results.append({
        "Feature": column,
        "Skewness before log": original_skew,
        "Skewness after log": log_skew
    })

skewness_df = pd.DataFrame(skewness_results)

print("\n========== SKEWNESS ANALYSIS ==========")
print(skewness_df.round(4).to_string(index=False))

# =========================================================
# STEP 3: CORRELATION ANALYSIS
# =========================================================

excluded_columns = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "delivery_time_min",
    "cancelled",
    "refund_issued",
    "is_value_outlier",
    "_merge_restaurant",
    "_merge_customer"
]

numeric_df = df.select_dtypes(include=np.number)

features = numeric_df.drop(
    columns=[
        column for column in excluded_columns
        if column in numeric_df.columns
    ]
)

correlations = (
    features.corrwith(df["delivery_time_min"])
    .dropna()
)

top_correlations = (
    correlations
    .to_frame(name="correlation")
    .assign(
        absolute_correlation=lambda x: x["correlation"].abs()
    )
    .sort_values("absolute_correlation", ascending=False)
    .head(3)
    .drop(columns="absolute_correlation")
    .reset_index(names="feature")
)

print("\n========== TOP 3 CORRELATED FEATURES ==========")
print(top_correlations.round(4).to_string(index=False))

# =========================================================
# STEP 4: LOAD DEDUPLICATED RAW DATA
# =========================================================

raw = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

raw = raw.drop_duplicates().copy()

print("\nDeduplicated raw dataset:", raw.shape)

# =========================================================
# STEP 5: ACCURACY
# =========================================================

items = pd.to_numeric(raw["items"], errors="coerce")
distance = pd.to_numeric(raw["distance_km"], errors="coerce")

zero_items = items < 1
negative_distance = distance < 0

accuracy_affected = (
    zero_items | negative_distance
).sum()

# =========================================================
# STEP 6: COMPLETENESS
# =========================================================

required_columns = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather"
]

missing_cells = int(
    raw[required_columns].isna().sum().sum()
)

missing_rows = raw[required_columns].isna().any(axis=1)

literal_na_rows = (
    raw["weather"].astype(str).str.strip() == "NA"
)

completeness_affected = (
    missing_rows | literal_na_rows
).sum()

# =========================================================
# STEP 7: CONSISTENCY
# =========================================================

# Detect alternate date format
alternate_date = raw["order_ts"].astype(str).str.match(
    r"^\d{2}/\d{2}/\d{4}"
)

# Detect city spelling and capitalisation issues
canonical_cities = [
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune"
]

normalised_city = (
    raw["city"]
    .astype(str)
    .str.strip()
    .str.title()
    .replace({"Bangalore": "Bengaluru"})
)

inconsistent_city = ~normalised_city.isin(canonical_cities)

# Detect currency values stored as text
currency_values = raw["order_value_inr"].astype(str).str.strip()

text_currency = currency_values.str.startswith("INR ")

consistency_affected = (
    alternate_date | inconsistent_city | text_currency
).sum()

alternate_date_count = int(alternate_date.sum())
inconsistent_city_count = int(inconsistent_city.sum())
text_currency_count = int(text_currency.sum())

# =========================================================
# STEP 8: TIMELINESS
# =========================================================

date_format_1 = pd.to_datetime(
    raw["order_ts"],
    format="%Y-%m-%d %H:%M",
    errors="coerce"
)

date_format_2 = pd.to_datetime(
    raw["order_ts"],
    format="%d/%m/%Y %H:%M",
    errors="coerce"
)

timestamps = date_format_1.fillna(date_format_2)

start_date = pd.Timestamp("2026-01-01 00:00:00")
end_date = pd.Timestamp("2026-04-30 23:59:59")
current_time = pd.Timestamp.now()

invalid_or_outside = (
    timestamps.isna()
    | (timestamps < start_date)
    | (timestamps > end_date)
)

future_dates = timestamps > current_time

timeliness_affected = (
    invalid_or_outside | future_dates
).sum()

# =========================================================
# STEP 9: BUILD DATA QUALITY TABLE
# =========================================================

quality_df = pd.DataFrame([
    {
        "Dimension": "Accuracy",
        "Defects found": (
            f"Zero-item orders: {int(zero_items.sum())}; "
            f"negative distances: {int(negative_distance.sum())}"
        ),
        "Affected rows": int(accuracy_affected),
        "Cleaning step": "Step 4 - Remove impossible values"
    },
    {
        "Dimension": "Completeness",
        "Defects found": (
            f"Missing cells in four monitored columns: {missing_cells}; "
            f"literal weather NA rows: {int(literal_na_rows.sum())}"
        ),
        "Affected rows": int(completeness_affected),
        "Cleaning step": (
            "Step 2 - Convert NA to missing; "
            "imputation performed separately"
        )
    },
    {
        "Dimension": "Consistency",
        "Defects found": (
            f"Alternate dates: {alternate_date_count}; "
            f"inconsistent cities: {inconsistent_city_count}; "
            f"text currency values: {text_currency_count}"
        ),
        "Affected rows": int(consistency_affected),
        "Cleaning step": (
            "Step 2 - Standardise strings; "
            "Step 3 - Correct data types"
        )
    },
    {
        "Dimension": "Timeliness",
        "Defects found": (
            f"Invalid/out-of-window dates: {int(invalid_or_outside.sum())}; "
            f"future dates: {int(future_dates.sum())}"
        ),
        "Affected rows": int(timeliness_affected),
        "Cleaning step": (
            "Step 3 - Parse timestamps; "
            "Step 4 - Validate date range"
        )
    }
])

print("\n========== DATA QUALITY ANALYSIS ==========")
print(quality_df.to_string(index=False))

# =========================================================
# STEP 10: SAVE EDA REPORT
# =========================================================

Path("reports").mkdir(exist_ok=True)

report = []

report.append("# Part A - Exploratory Data Analysis\n")

report.append("## 1. Skewness Analysis\n")
report.append(
    skewness_df.to_markdown(index=False, floatfmt=".4f")
)

report.append("\n## 2. Top Three Correlated Features\n")
report.append(
    top_correlations.to_markdown(index=False, floatfmt=".4f")
)

report.append(
    "\nCorrelation measures linear association, not causation.\n"
)

report.append("\n## 3. Data Quality Analysis\n")
report.append(
    quality_df.to_markdown(index=False)
)

report.append(
    "\n## 4. Interpretation\n"
    "- Positive skewness indicates a longer right tail.\n"
    "- Log transformation may reduce positive skewness.\n"
    "- Correlation does not establish causation.\n"
    "- Data quality was assessed on the deduplicated raw dataset.\n"
    "- Skewness and correlation were calculated using training data only.\n"
)

with open(
    "reports/partA_eda.md",
    "w",
    encoding="utf-8"
) as file:
    file.write("\n".join(report))

print("\nEDA report saved: reports/partA_eda.md")
print("\nPART A EDA COMPLETED")