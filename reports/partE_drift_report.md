# Part E - Data Drift Detection

## Dataset configuration

- Reference dataset: `train.csv`
- Comparison dataset: `test.csv`
- Reference rows: 9568
- Test rows: 2392
- Data source: synthetic project datasets.
- This is an offline comparison, not live production monitoring.

## Methods

- Numeric variables: two-sided KS two-sample test and PSI.
- KS significance level: 0.05.
- Numeric PSI uses reference-data decile boundaries.
- Duplicate quantile boundaries are removed before binning.
- Weather: categorical PSI using reference categories and an OTHER bucket.
- Missing weather values are represented by a separate category.
- Minimum sample size for interpretation: 100 observations.
- PSI below 0.10: stable.
- PSI from 0.10 to below 0.20: moderate drift.
- PSI at or above 0.20: significant drift.

## Required numeric variables

`items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `promo_used`.

`prep_time_min` and `rider_load` are monitored as operational input variables. Monitoring them does not automatically make them approved model features; feature eligibility must follow the project's leakage review.

## Comparison 1: Baseline training vs test

| Feature | Type | KS statistic | KS p-value | PSI | Actual PSI bins/categories | PSI status |
|---|---|---:|---:|---:|---:|---|
| items | numeric | 0.008048 | 0.999620 | 0.000744 | 6 | STABLE |
| order_value_inr | numeric | 0.013273 | 0.886114 | 0.001676 | 10 | STABLE |
| distance_km | numeric | 0.014177 | 0.847073 | 0.003085 | 10 | STABLE |
| prep_time_min | numeric | 0.014361 | 0.832381 | 0.002971 | 10 | STABLE |
| rider_load | numeric | 0.004769 | 1.000000 | 0.000899 | 5 | STABLE |
| promo_used | numeric | 0.008048 | 0.999620 | 0.000000 | 1 | STABLE |
| weather | categorical | N/A | N/A | 0.000682 | 5 | STABLE |

## Comparison 2: Deliberately shifted test dataset

- Distance increased by 4.0 km for every row with a valid distance.
- Weather target: 598 heavy_rain rows out of 2392.
- Actual heavy_rain proportion: 25.0000%.
- Other weather categories, including missing values, were eligible for relabelling.
- Random seed: 42.

| Feature | Type | KS statistic | KS p-value | PSI | Actual PSI bins/categories | PSI status |
|---|---|---:|---:|---:|---:|---|
| items | numeric | 0.008048 | 0.999620 | 0.000744 | 6 | STABLE |
| order_value_inr | numeric | 0.013273 | 0.886114 | 0.001676 | 10 | STABLE |
| distance_km | numeric | 0.617845 | 0.000000 | 7.657683 | 10 | SIGNIFICANT_DRIFT |
| prep_time_min | numeric | 0.014361 | 0.832381 | 0.002971 | 10 | STABLE |
| rider_load | numeric | 0.004769 | 1.000000 | 0.000899 | 5 | STABLE |
| promo_used | numeric | 0.008048 | 0.999620 | 0.000000 | 1 | STABLE |
| weather | categorical | N/A | N/A | 0.232816 | 5 | SIGNIFICANT_DRIFT |

## Actual PSI bin counts

The numeric PSI bin count is calculated after duplicate quantile edges are removed. It can be lower than ten when reference values contain repeated values.

| Comparison | Feature | Actual bins/categories |
|---|---|---:|
| baseline_train_vs_test | items | 6 |
| baseline_train_vs_test | order_value_inr | 10 |
| baseline_train_vs_test | distance_km | 10 |
| baseline_train_vs_test | prep_time_min | 10 |
| baseline_train_vs_test | rider_load | 5 |
| baseline_train_vs_test | promo_used | 1 |
| baseline_train_vs_test | weather | 5 |
| shifted_train_vs_test | items | 6 |
| shifted_train_vs_test | order_value_inr | 10 |
| shifted_train_vs_test | distance_km | 10 |
| shifted_train_vs_test | prep_time_min | 10 |
| shifted_train_vs_test | rider_load | 5 |
| shifted_train_vs_test | promo_used | 1 |
| shifted_train_vs_test | weather | 5 |

## Retraining and investigation policy

1. PSI below 0.10: continue monitoring; no drift-triggered retraining.
2. PSI from 0.10 to below 0.20: investigate the feature and monitor subsequent batches.
3. PSI at or above 0.20: trigger a data-quality and model-performance investigation.
4. A KS p-value below 0.05 is evidence of a distribution difference, not an automatic retraining instruction.
5. Retraining should occur only after confirming material and persistent drift, checking data quality and leakage, obtaining suitable new labelled data, and validating the candidate model against the existing model.
6. Do not deploy a retrained model unless it passes the project's release gates and responsible-AI checks.

## Limitations

- The comparison uses synthetic training and test datasets.
- The deliberately shifted dataset is an in-memory copy; the original test CSV is not modified.
- Privacy-safe API logs do not contain raw request features, so this workflow does not measure live traffic drift.
- Statistical significance does not necessarily imply operationally meaningful drift.
- Drift alone does not prove that model performance has degraded.

## Output files

- Results CSV: `reports\partE_drift_results.csv`
- Report: `reports\partE_drift_report.md`
