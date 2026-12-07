
import numpy as np
import pandas as pd
from pathlib import Path


# STEP 1: LOAD THE SAME ENRICHED TRAINING DATA
df = pd.read_csv("data/train_enriched.csv")

print("Training dataset shape:", df.shape)
print("Cities:", sorted(df["city"].unique()))
print("Weather categories:", sorted(df["weather"].unique()))

# STEP 2: DEFINE CATEGORY ORDER
cities = np.array([
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune"
])

weather_categories = np.array([
    "clear",
    "rain",
    "heavy_rain"
])

# STEP 3: PANDAS AGGREGATION
# Mean delivery time, order count and cancellation rate
pandas_city_weather = (
    df.groupby(["city", "weather"])
    .agg(
        mean_delivery_time=("delivery_time_min", "mean"),
        order_count=("order_id", "count"),
        cancellation_rate=("cancelled", "mean")
    )
    .reset_index()
)

print("\n========== PANDAS: CITY AND WEATHER ==========")
print(pandas_city_weather.to_string(index=False))

# STEP 4: PANDAS - PERCENTAGE OF ORDERS ABOVE 60 MINUTES
df["is_late"] = (df["delivery_time_min"] > 60).astype(int)

pandas_late = (
    df.groupby("city")
    .agg(
        total_orders=("order_id", "count"),
        late_orders=("is_late", "sum")
    )
)

pandas_late["late_percentage"] = (
    pandas_late["late_orders"] /
    pandas_late["total_orders"] * 100
)

pandas_late = pandas_late.reset_index()

print("\n========== PANDAS: LATE DELIVERIES BY CITY ==========")
print(pandas_late.to_string(index=False))

# STEP 5: CONVERT COLUMNS TO NUMPY ARRAYS
delivery = df["delivery_time_min"].to_numpy(dtype=float)
city_array = df["city"].to_numpy()
weather_array = df["weather"].to_numpy()

# STEP 6: NUMPY - PERCENTAGE OF LATE ORDERS PER CITY
city_masks = city_array[:, None] == cities[None, :]

total_orders = city_masks.sum(axis=0)

late_orders = (
    city_masks & (delivery[:, None] > 60)
).sum(axis=0)

numpy_late_percentage = (
    late_orders / total_orders * 100
)

numpy_late = pd.DataFrame({
    "city": cities,
    "numpy_late_percentage": numpy_late_percentage
})

print("\n========== NUMPY: LATE DELIVERIES BY CITY ==========")
print(numpy_late.to_string(index=False))

# STEP 7: NUMPY - 5 BY 3 MEAN DELIVERY TIME MATRIX
city_weather_masks = (
    (city_array[:, None, None] == cities[None, :, None]) &
    (weather_array[:, None, None] ==
     weather_categories[None, None, :])
)

delivery_3d = delivery[:, None, None]

delivery_sums = np.where(
    city_weather_masks,
    delivery_3d,
    0
).sum(axis=0)

group_counts = city_weather_masks.sum(axis=0)

numpy_mean_matrix = np.divide(
    delivery_sums,
    group_counts,
    out=np.full((len(cities), len(weather_categories)), np.nan),
    where=group_counts != 0
)

numpy_matrix_df = pd.DataFrame(
    numpy_mean_matrix,
    index=cities,
    columns=weather_categories
)

print("\n========== NUMPY: MEAN DELIVERY TIME MATRIX ==========")
print(numpy_matrix_df.round(4))

# STEP 8: RECOMPUTE PANDAS MATRIX FOR COMPARISON
pandas_mean_matrix = (
    pandas_city_weather
    .pivot(
        index="city",
        columns="weather",
        values="mean_delivery_time"
    )
    .reindex(index=cities, columns=weather_categories)
)

# STEP 9: ASSERT PANDAS AND NUMPY RESULTS MATCH
# STEP 9: COMPARE PANDAS AND NUMPY RESULTS

pandas_late_values = (
    pandas_late
    .set_index("city")
    .reindex(cities)["late_percentage"]
    .to_numpy()
)

# Calculate absolute differences
late_difference = np.abs(
    pandas_late_values - numpy_late_percentage
)

mean_difference = np.abs(
    pandas_mean_matrix.to_numpy() - numpy_mean_matrix
)

# Maximum absolute differences
max_late_difference = np.max(late_difference)
max_mean_difference = np.nanmax(mean_difference)

print("\n========== VALIDATION ==========")
print(
    "Maximum absolute difference (late delivery %):",
    max_late_difference
)
print(
    "Maximum absolute difference (mean delivery time):",
    max_mean_difference
)

# Validate results
assert max_late_difference < 1e-6, (
    "Pandas and NumPy late-delivery percentages do not match!"
)

assert max_mean_difference < 1e-6, (
    "Pandas and NumPy mean delivery times do not match!"
)

print("\nPandas and NumPy results match!")
print("Tolerance: 1e-6")


# STEP 10: SAVE RESULTS
Path("reports").mkdir(exist_ok=True)

pandas_city_weather.to_csv(
    "reports/partA_city_weather_aggregation.csv",
    index=False
)

pandas_late.to_csv(
    "reports/partA_city_late_deliveries.csv",
    index=False
)

numpy_matrix_df.to_csv(
    "reports/partA_numpy_mean_matrix.csv"
)

print("\nAggregation reports saved successfully!")
print("\nPART A AGGREGATION COMPLETED")