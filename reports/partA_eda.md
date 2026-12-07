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

## 4. Interpretation
- Positive skewness indicates a longer right tail.
- Log transformation may reduce positive skewness.
- Correlation does not establish causation.
- Data quality was assessed on the deduplicated raw dataset.
- Skewness and correlation were calculated using training data only.
