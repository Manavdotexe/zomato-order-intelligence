# Part A - Exploratory Data Analysis

## 1. Skewness Analysis

| Feature           |   Skewness before log |   Skewness after log |
|:------------------|----------------------:|---------------------:|
| delivery_time_min |                0.7173 |              -0.0730 |
| order_value_inr   |               10.5778 |               0.6741 |

## 2. Top Three Correlated Features

| feature       |   correlation |
|:--------------|--------------:|
| distance_km   |        0.7820 |
| prep_time_min |        0.3703 |
| avg_prep_min  |        0.3310 |

Correlation measures linear association, not causation.


## 3. Data Quality Analysis

| Dimension    | Defects found                                                               |   Affected rows | Cleaning step                                                   |
|:-------------|:----------------------------------------------------------------------------|----------------:|:----------------------------------------------------------------|
| Accuracy     | Zero-item orders: 25; negative distances: 15                                |              40 | Step 4 - Remove impossible values                               |
| Completeness | Missing cells in four monitored columns: 1200; literal weather NA rows: 240 |            1382 | Step 2 - Convert NA to missing; imputation performed separately |
| Consistency  | Alternate dates: 2400; inconsistent cities: 0; text currency values: 1200   |            3368 | Step 2 - Standardise strings; Step 3 - Correct data types       |
| Timeliness   | Invalid/out-of-window dates: 0; future dates: 0                             |               0 | Step 3 - Parse timestamps; Step 4 - Validate date range         |

## 4. Visualisations

All Part A figures are generated reproducibly into `reports/figures/partA/` (excluded from Git via `.gitignore`; regenerate locally with `python scripts/partA_visualisations.py` after installing `requirements-visualization.txt`) from `data/train_enriched.csv` (`n=9,568`) and `reports/partA_city_weather_aggregation.csv`:

1. **Delivery Time Distribution** (`reports/figures/partA/delivery_time_distribution.png`):
   - `delivery_time_min` has a mild right tail (`skew = 0.7173`, mean `53.92 min`, median `52.10 min`).
2. **Order Value Distribution & Log Transformation** (`reports/figures/partA/order_value_distribution_log.png`):
   - High-value outlier orders create strong positive skewness (`10.5778`, raw mean `₹1,017.1` vs. median `₹712.0`); applying `log1p` compresses the extreme right tail and reduces skewness to `0.6741`.
3. **Numeric Correlation Heatmap** (`reports/figures/partA/numeric_correlation_heatmap.png`):
   - Among non-leaky features, `distance_km` (`r = 0.78`), `prep_time_min` (`r = 0.37`), and restaurant `avg_prep_min` (`r = 0.33`) exhibit the strongest positive linear associations with `delivery_time_min`, whereas `items` and `order_value_inr` (`r = 0.88`) and `prep_time_min` and `avg_prep_min` (`r = 0.85`) are strongly collinear pairs.
4. **City & Weather Comparison** (`reports/figures/partA/city_weather_delivery_and_cancellation.png`):
   - Mean delivery time rises consistently from clear weather (`~51.4–51.7 min`) to rain (`~56.7–58.1 min`) and heavy rain (`~64.6–67.7 min`) across all five cities, while cancellation rates roughly double to triple during `heavy_rain` (`11.8%–16.4%`) relative to `clear` weather (`5.1%–7.3%`).

## 5. Interpretation
- Positive skewness indicates a longer right tail.
- Log transformation may reduce positive skewness.
- Correlation does not establish causation.
- Data quality was assessed on the deduplicated raw dataset.
- Skewness and correlation were calculated using training data only.
