
# Part E — Responsible AI: City-wise Fairness Audit

## 1. Objective

Evaluate whether ETA prediction and cancellation-risk classification performance differs across five city groups: Bengaluru, Delhi, Hyderabad, Mumbai and Pune.

The evaluation uses the held-out test dataset and the saved models. The cancellation model uses the previously selected global threshold of 0.58.

The audit evaluates:
- ETA prediction error across cities.
- Cancellation classification performance across cities.
- Selection rate, true-positive rate, false-positive rate and precision.
- Aggregate fairness measures: demographic parity difference, equal opportunity difference and selection ratio.
- Statistical uncertainty using bootstrap confidence intervals.

## 2. Dataset

- Held-out test orders: 2,392
- Bengaluru: 518
- Delhi: 450
- Hyderabad: 426
- Mumbai: 525
- Pune: 473

The dataset contains city and customer identifiers but no protected demographic attributes. Therefore, this is a geographic/service-group audit, not a complete protected-group fairness assessment.

## 3. ETA prediction performance

| City | Orders | MAE (minutes) | RMSE (minutes) |
|---|---:|---:|---:|
| Bengaluru | 518 | 4.6389 | 5.8640 |
| Delhi | 450 | 4.5543 | 5.9661 |
| Hyderabad | 426 | 4.2584 | 5.8907 |
| Mumbai | 525 | 4.6941 | 6.1015 |
| Pune | 473 | 5.0741 | 6.6921 |

Pune has the highest observed MAE, while Hyderabad has the lowest. The overall test MAE is 4.6534 minutes.

## 4. Cancellation-risk classification performance

The cancellation threshold is 0.58.

| City | Precision | Recall (TPR) | F1 | PR-AUC |
|---|---:|---:|---:|---:|
| Bengaluru | 0.1446 | 0.3636 | 0.2069 | 0.1265 |
| Delhi | 0.2258 | 0.5600 | 0.3218 | 0.3054 |
| Hyderabad | 0.2419 | 0.5172 | 0.3297 | 0.1939 |
| Mumbai | 0.1442 | 0.5172 | 0.2256 | 0.2846 |
| Pune | 0.2388 | 0.3902 | 0.2963 | 0.3164 |

Overall test precision is 0.1905 and recall is 0.4586.

Bengaluru has the lowest observed recall and F1. Mumbai has the lowest precision despite moderate recall. These results indicate differences in model behaviour across city groups.

## 5. City-wise fairness metrics

The following metrics were calculated using the global cancellation threshold of 0.58.

- **Selection rate:** Fraction of orders predicted as cancellations.
- **True-positive rate (TPR):** Fraction of actual cancellations correctly identified.
- **False-positive rate (FPR):** Fraction of non-cancellations incorrectly flagged.
- **Precision:** Fraction of predicted cancellations that were actual cancellations.

| City | Orders | Selection Rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 0.1602 | 0.3636 | 0.1464 | 0.1446 |
| Delhi | 450 | 0.1378 | 0.5600 | 0.1129 | 0.2258 |
| Hyderabad | 426 | 0.1455 | 0.5172 | 0.1184 | 0.2419 |
| Mumbai | 525 | 0.1981 | 0.5172 | 0.1794 | 0.1442 |
| Pune | 473 | 0.1416 | 0.3902 | 0.1181 | 0.2388 |

### 5.1 Aggregate fairness measures

| Measure | Result | Interpretation |
|---|---:|---|
| Demographic Parity Difference (DPD) | 0.0603 | Maximum selection-rate gap across cities |
| Equal Opportunity Difference (EOD) | 0.1964 | Maximum TPR gap across cities |
| Selection Ratio | 0.6955 | Lowest selection rate divided by highest |

**Selection ratio assessment: FLAGGED (below 0.80).**

The measures are calculated as follows:

- DPD = Maximum city selection rate − Minimum city selection rate.
- EOD = Maximum city TPR − Minimum city TPR.
- Selection ratio = Minimum city selection rate / Maximum city selection rate.

The selection ratio is 0.6955, below the 0.80 screening threshold. This indicates that the lowest city selection rate is approximately 69.6% of the highest city selection rate.

The DPD is 0.0603, indicating a selection-rate difference of approximately 6.03 percentage points. The EOD is 0.1964, indicating a maximum difference of 19.64 percentage points in true-positive rates.

These measures identify differences that warrant investigation. They do not independently establish discrimination or prove that the model treats any group unfairly.

## 6. Business cost analysis

False-negative cost: INR 120
False-positive cost: INR 15

| City | Cost per 1,000 orders (INR) |
|---|---:|
| Bengaluru | 6920.85 |
| Delhi | 4533.33 |
| Hyderabad | 5598.59 |
| Mumbai | 5742.86 |
| Pune | 7959.83 |

Pune has the highest estimated cost per 1,000 orders, followed by Bengaluru. These are estimates based on the specified cost assumptions, not actual operational losses.

## 7. Bootstrap confidence intervals

A percentile bootstrap with 2,000 resamples per city and random seed 42 was used to estimate 95% confidence intervals.

### ETA MAE

| City | Estimate | 95% CI |
|---|---:|---:|
| Bengaluru | 4.639 | 4.332–4.943 |
| Delhi | 4.554 | 4.214–4.910 |
| Hyderabad | 4.258 | 3.885–4.666 |
| Mumbai | 4.694 | 4.363–5.022 |
| Pune | 5.074 | 4.699–5.494 |

### Cancellation precision

| City | Estimate | 95% CI |
|---|---:|---:|
| Bengaluru | 0.145 | 0.074–0.225 |
| Delhi | 0.226 | 0.127–0.339 |
| Hyderabad | 0.242 | 0.143–0.351 |
| Mumbai | 0.144 | 0.080–0.212 |
| Pune | 0.239 | 0.140–0.348 |

### Cancellation recall

| City | Estimate | 95% CI |
|---|---:|---:|
| Bengaluru | 0.364 | 0.200–0.543 |
| Delhi | 0.560 | 0.364–0.750 |
| Hyderabad | 0.517 | 0.333–0.708 |
| Mumbai | 0.517 | 0.333–0.704 |
| Pune | 0.390 | 0.244–0.543 |

### Cancellation F1

| City | Estimate | 95% CI |
|---|---:|---:|
| Bengaluru | 0.207 | 0.109–0.306 |
| Delhi | 0.322 | 0.194–0.447 |
| Hyderabad | 0.330 | 0.205–0.452 |
| Mumbai | 0.226 | 0.129–0.319 |
| Pune | 0.296 | 0.182–0.404 |

## 8. Responsible AI findings

1. ETA errors are relatively close across cities, although Pune has the highest observed MAE.
2. Cancellation classification metrics vary more substantially across cities.
3. Bengaluru has the weakest observed cancellation recall and F1.
4. Mumbai has the highest cancellation selection rate and false-positive rate.
5. The selection ratio is 0.6955, below the 0.80 screening threshold. This warrants further investigation.
6. The equal opportunity difference is 0.1964, showing a noticeable gap in cancellation detection rates across cities.
7. Confidence intervals are relatively wide for cancellation metrics, reflecting limited positive examples in each city.
8. A single global threshold produces different precision-recall trade-offs across city groups.
9. These observations indicate potential disparities requiring investigation, not proof of discrimination.

## 9. Limitations

- The audit covers five geographic groups only.
- Protected demographic attributes are unavailable.
- Each city has a relatively small number of actual cancellation events.
- Bootstrap intervals are conditional on the fixed trained models and threshold.
- The percentile intervals are not formal pairwise significance tests.
- The selection ratio is used as a screening measure and does not establish discrimination by itself.
- Demographic parity and equal opportunity are applied here as city-level comparisons; they should not be interpreted as a complete protected-group fairness assessment.
- City-level differences may be influenced by order composition, restaurant characteristics, distance, weather and other factors.
- The results are based on synthetic project data and should not be interpreted as real-world Zomato performance.

## 10. Recommended future improvements

- Collect more representative evaluation observations for every city.
- Monitor ETA errors, selection rates, TPR, FPR and precision over time by city.
- Investigate differences in order mix and feature distributions across cities.
- Examine the causes of Bengaluru's lower cancellation recall and Mumbai's higher false-positive rate.
- Evaluate calibration and threshold behaviour before considering any threshold changes.
- Do not change thresholds using the held-out test results; use a separate validation process for future decisions.
- Conduct further fairness evaluation if appropriate, lawful and reliable demographic data becomes available.
- Keep the test set independent when making future model or threshold decisions.

## 11. Conclusion

The ETA model shows relatively consistent performance across the evaluated cities, while cancellation-risk classification has more noticeable city-level variation.

The aggregate fairness audit reports a demographic parity difference of 0.0603, equal opportunity difference of 0.1964 and selection ratio of 0.6955. The selection ratio triggers the 0.80 screening flag and indicates a need for further investigation.

Bengaluru's lower observed cancellation recall, Mumbai's higher false-positive rate, and Pune's higher ETA error and estimated business cost warrant attention.

The audit provides a baseline for responsible monitoring. It does not establish that the models are free from bias or that any observed difference is caused by unfair treatment.
