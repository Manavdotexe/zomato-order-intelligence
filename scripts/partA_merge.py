
import pandas as pd


# =====================================================
# STEP 1: LOAD DATASETS
# =====================================================

train = pd.read_csv("data/train_imputed.csv")
test = pd.read_csv("data/test_imputed.csv")

restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv")

print("Original training shape:", train.shape)
print("Original testing shape:", test.shape)

print("\nRestaurants shape:", restaurants.shape)
print("Customers shape:", customers.shape)


# =====================================================
# STEP 2: VALIDATE REFERENCE TABLES
# =====================================================

assert restaurants["restaurant_id"].is_unique, (
    "Duplicate restaurant IDs found"
)

assert customers["customer_id"].is_unique, (
    "Duplicate customer IDs found"
)

print("\nReference table validation passed!")


# =====================================================
# STEP 3: PREPARE CUSTOMER DATA
# =====================================================

# Orders already contain their own city column.
# Drop customers.city to avoid duplicate city columns.

customers = customers.drop(columns=["city"])


# =====================================================
# STEP 4: MERGE RESTAURANT DATA
# =====================================================

train = train.merge(
    restaurants,
    on="restaurant_id",
    how="left",
    validate="many_to_one",
    indicator="_merge_restaurant"
)

test = test.merge(
    restaurants,
    on="restaurant_id",
    how="left",
    validate="many_to_one",
    indicator="_merge_restaurant"
)


# =====================================================
# STEP 5: MERGE CUSTOMER DATA
# =====================================================

train = train.merge(
    customers,
    on="customer_id",
    how="left",
    validate="many_to_one",
    indicator="_merge_customer"
)

test = test.merge(
    customers,
    on="customer_id",
    how="left",
    validate="many_to_one",
    indicator="_merge_customer"
)


# =====================================================
# STEP 6: CHECK MERGE RESULTS
# =====================================================

print("\nRestaurant merge - Training:")
print(train["_merge_restaurant"].value_counts())

print("\nCustomer merge - Training:")
print(train["_merge_customer"].value_counts())

print("\nRestaurant merge - Testing:")
print(test["_merge_restaurant"].value_counts())

print("\nCustomer merge - Testing:")
print(test["_merge_customer"].value_counts())


# =====================================================
# STEP 7: ASSERT ALL RECORDS MATCHED
# =====================================================

assert (train["_merge_restaurant"] == "both").all()
assert (train["_merge_customer"] == "both").all()

assert (test["_merge_restaurant"] == "both").all()
assert (test["_merge_customer"] == "both").all()

print("\nAll restaurant and customer records matched!")


# =====================================================
# STEP 8: VERIFY ROW COUNTS
# =====================================================

assert len(train) == 9568
assert len(test) == 2392

assert train["order_id"].is_unique
assert test["order_id"].is_unique

print("\nTraining shape after merging:", train.shape)
print("Testing shape after merging:", test.shape)


# =====================================================
# STEP 9: VERIFY MISSING VALUES
# =====================================================

print("\nTraining missing values:")
print(train.isna().sum())

print("\nTesting missing values:")
print(test.isna().sum())


# =====================================================
# STEP 10: SAVE ENRICHED DATASETS
# =====================================================

train.to_csv(
    "data/train_enriched.csv",
    index=False
)

test.to_csv(
    "data/test_enriched.csv",
    index=False
)

print("\nEnriched datasets saved successfully!")


# =====================================================
# STEP 11: FINAL VALIDATION
# =====================================================

assert train.shape[0] == 9568
assert test.shape[0] == 2392

assert train["cuisine"].notna().all()
assert train["rating"].notna().all()
assert train["monthly_orders"].notna().all()

assert test["cuisine"].notna().all()
assert test["rating"].notna().all()
assert test["monthly_orders"].notna().all()

print("\n======================================")
print("PART A DATA MERGING COMPLETED")
print("======================================")
