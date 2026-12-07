
import pandas as pd

from sklearn.model_selection import train_test_split

from src.cleaning import load_raw_data, clean_orders


# =====================================================
# STEP 0-4: LOAD AND CLEAN DATA
# =====================================================

raw_df = load_raw_data()

print("Step 0 - Raw:", len(raw_df))

df = clean_orders(raw_df)

print("\nStep 4 - Cleaned:", len(df))


# =====================================================
# STEP 5: DATA VALIDATION
# =====================================================

assert df["order_id"].is_unique

expected_cities = {
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune"
}

assert set(df["city"].unique()) == expected_cities

assert (df["items"] >= 1).all()

assert (df["distance_km"].dropna() > 0).all()

assert df["order_ts"].notna().all()

assert pd.api.types.is_numeric_dtype(
    df["order_value_inr"]
)

assert df["order_ts"].between(
    "2026-01-01",
    "2026-04-30 23:59"
).all()

print("\nAll data validation checks passed!")


# =====================================================
# STEP 6: STRATIFIED TRAIN-TEST SPLIT
# =====================================================

train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["cancelled"]
)

train_df.to_csv("data/train.csv", index=False)
test_df.to_csv("data/test.csv", index=False)

print("\nTrain shape:", train_df.shape)
print("Test shape:", test_df.shape)


# =====================================================
# STEP 7: CANCELLATION DISTRIBUTION
# =====================================================

print("\nCancellation distribution:")

print(
    "\nOriginal dataset:\n",
    df["cancelled"].value_counts(normalize=True).sort_index()
)

print(
    "\nTraining dataset:\n",
    train_df["cancelled"].value_counts(normalize=True).sort_index()
)

print(
    "\nTesting dataset:\n",
    test_df["cancelled"].value_counts(normalize=True).sort_index()
)


# =====================================================
# STEP 8: VERIFY TRAIN-TEST SPLIT
# =====================================================

assert len(train_df) + len(test_df) == len(df)

assert set(train_df["order_id"]).isdisjoint(
    set(test_df["order_id"])
)

assert abs(
    train_df["cancelled"].mean() - df["cancelled"].mean()
) < 0.01

assert abs(
    test_df["cancelled"].mean() - df["cancelled"].mean()
) < 0.01

print("\nTrain-test split validation passed!")


# =====================================================
# STEP 9: TRAINING-ONLY IMPUTATION
# =====================================================

numeric_columns = [
    "distance_km",
    "prep_time_min",
    "rider_load"
]

# Calculate medians using training data only
numeric_medians = train_df[numeric_columns].median()

# Calculate weather mode using training data only
weather_mode = train_df["weather"].mode()[0]

print("\nTraining medians:")
print(numeric_medians)

print("\nTraining weather mode:")
print(weather_mode)


# =====================================================
# STEP 10: APPLY IMPUTATION
# =====================================================

train_imputed = train_df.copy()
test_imputed = test_df.copy()

train_imputed[numeric_columns] = (
    train_imputed[numeric_columns].fillna(numeric_medians)
)

test_imputed[numeric_columns] = (
    test_imputed[numeric_columns].fillna(numeric_medians)
)

train_imputed["weather"] = (
    train_imputed["weather"].fillna(weather_mode)
)

test_imputed["weather"] = (
    test_imputed["weather"].fillna(weather_mode)
)


# =====================================================
# STEP 11: VERIFY IMPUTATION
# =====================================================

assert train_imputed.isna().sum().sum() == 0

assert test_imputed.isna().sum().sum() == 0

print("\nImputation validation passed!")

print("\nImputed training shape:", train_imputed.shape)
print("Imputed testing shape:", test_imputed.shape)


# =====================================================
# STEP 12: IQR-BASED OUTLIER DETECTION
# =====================================================

# Calculate quartiles using training data only
Q1 = train_imputed["order_value_inr"].quantile(0.25)
Q3 = train_imputed["order_value_inr"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - (1.5 * IQR)
upper_bound = Q3 + (1.5 * IQR)

print("\n========== IQR OUTLIER ANALYSIS ==========")

print("Q1:", round(Q1, 2))
print("Q3:", round(Q3, 2))
print("IQR:", round(IQR, 2))
print("Lower bound:", round(lower_bound, 2))
print("Upper bound:", round(upper_bound, 2))


# Flag training outliers
train_imputed["is_value_outlier"] = (
    (train_imputed["order_value_inr"] < lower_bound) |
    (train_imputed["order_value_inr"] > upper_bound)
).astype(int)


# Apply training boundaries to testing data
test_imputed["is_value_outlier"] = (
    (test_imputed["order_value_inr"] < lower_bound) |
    (test_imputed["order_value_inr"] > upper_bound)
).astype(int)


# Count outliers
train_outliers = train_imputed["is_value_outlier"].sum()
test_outliers = test_imputed["is_value_outlier"].sum()

print("\nTraining outliers:", train_outliers)
print("Testing outliers:", test_outliers)

print(
    "Training outlier percentage:",
    round(train_imputed["is_value_outlier"].mean() * 100, 2),
    "%"
)

print(
    "Testing outlier percentage:",
    round(test_imputed["is_value_outlier"].mean() * 100, 2),
    "%"
)


# =====================================================
# STEP 13: OUTLIER VALIDATION
# =====================================================

assert train_imputed["is_value_outlier"].isin([0, 1]).all()

assert test_imputed["is_value_outlier"].isin([0, 1]).all()

assert train_imputed.isna().sum().sum() == 0

assert test_imputed.isna().sum().sum() == 0

print("\nIQR outlier validation passed!")


# =====================================================
# STEP 14: SAVE FINAL DATASETS
# =====================================================

train_imputed.to_csv(
    "data/train_imputed.csv",
    index=False
)

test_imputed.to_csv(
    "data/test_imputed.csv",
    index=False
)

print("\nSaved final datasets:")
print("data/train_imputed.csv")
print("data/test_imputed.csv")


# =====================================================
# STEP 15: FINAL VALIDATION
# =====================================================

assert len(train_imputed) == 9568

assert len(test_imputed) == 2392

assert "is_value_outlier" in train_imputed.columns

assert "is_value_outlier" in test_imputed.columns

assert train_imputed.isna().sum().sum() == 0
assert test_imputed.isna().sum().sum() == 0

print("\n======================================")
print("PART A CLEANING PIPELINE COMPLETED")
print("======================================")
