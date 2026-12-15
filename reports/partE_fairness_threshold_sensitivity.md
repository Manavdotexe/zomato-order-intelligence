# Part E — Responsible AI: Five-City Cancellation Threshold Sensitivity Audit

## 1. Purpose & Non-Optimisation Scope

This report provides a descriptive sensitivity audit examining how varying the global cancellation classification threshold affects overall performance, operating cost, per-city recall/selection rates, and aggregate five-city fairness measures on the held-out test set (`data/test.csv`, `n = 2,392`).

- **Canonical production threshold preserved:** **`0.58`** (loaded unmodified from `models/cancel_threshold.json`, originally selected from 5-fold stratified out-of-fold training probabilities under `₹120` FN and `₹15` FP costs).
- **Non-optimisation rule:** Test-set sensitivity results are **never** used to re-tune or replace the `0.58` production threshold, nor to cherry-pick a threshold solely to clear the `0.80` selection-ratio screen.
- **Synthetic & geographic limitations:** All data is synthetic and lacks protected demographic attributes; city-level comparisons (`Bengaluru`, `Delhi`, `Hyderabad`, `Mumbai`, `Pune`) are geographic/service-group diagnostics rather than a protected-class fairness proof.

## 2. Methodology

- **Single-pass scoring:** `models/cancel_pipeline.joblib` runs `predict_proba` once over `data/test.csv`, and probabilities are evaluated across the ten thresholds `[0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.58, 0.60, 0.65, 0.70]`.
- **Zero-denominator conventions:** `precision = 0.0` when `TP + FP == 0`; `TPR = NaN` when `TP + FN == 0`; `FPR = NaN` when `FP + TN == 0`; `F1 = 0.0` when `precision + TPR == 0`; `selection_ratio = NaN` when maximum city selection rate is `0`.
- **Stratified bootstrap CIs:** `2,000` resamples with replacement within each city (`random_seed = 42`), reporting `95%` percentile intervals over DPD, EOD, selection ratio, overall cost per 1,000 orders, and per-city selection rates and TPR.

## 3. Overall Performance, Cost & Aggregate Fairness Across Thresholds

| Threshold | Flags (Sel Rate) | Precision | Recall | F1 | Cost / 1,000 INR [95% CI] | DPD [95% CI] | EOD [95% CI] | Selection Ratio [95% CI] | `< 0.80` Screen |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.30 | 999 (0.4176) | 0.1161 | 0.7389 | 0.2007 | 7594.06 [6941.73, 8296.40] | 0.0889 [0.0530, 0.1565] | 0.1690 [0.0979, 0.4140] | 0.8095 [0.6857, 0.8802] | Not flagged |
| 0.35 | 851 (0.3558) | 0.1304 | 0.7070 | 0.2202 | 6948.16 [6270.90, 7656.77] | 0.0990 [0.0578, 0.1619] | 0.2422 [0.1222, 0.4584] | 0.7559 [0.6297, 0.8506] | FLAGGED |
| 0.40 | 715 (0.2989) | 0.1455 | 0.6624 | 0.2385 | 6490.38 [5800.43, 7242.89] | 0.0978 [0.0587, 0.1556] | 0.1733 [0.0940, 0.4362] | 0.7179 [0.5833, 0.8181] | FLAGGED |
| 0.45 | 594 (0.2483) | 0.1582 | 0.5987 | 0.2503 | 6295.99 [5524.35, 7105.09] | 0.0851 [0.0536, 0.1451] | 0.1775 [0.1071, 0.4562] | 0.7191 [0.5615, 0.8052] | FLAGGED |
| 0.50 | 499 (0.2086) | 0.1703 | 0.5414 | 0.2591 | 6208.19 [5392.82, 7073.74] | 0.0713 [0.0425, 0.1311] | 0.1918 [0.1017, 0.4644] | 0.7206 [0.5395, 0.8137] | FLAGGED |
| 0.55 | 429 (0.1793) | 0.1911 | 0.5223 | 0.2799 | 5938.55 [5110.63, 6779.00] | 0.0725 [0.0440, 0.1256] | 0.1817 [0.1062, 0.4591] | 0.6772 [0.4974, 0.7780] | FLAGGED |
| **0.58*** | 378 (0.1580) | 0.1905 | 0.4586 | 0.2692 | 6183.11 [5311.45, 7067.31] | 0.0603 [0.0342, 0.1122] | 0.1964 [0.1245, 0.4787] | 0.6955 [0.5000, 0.8079] | FLAGGED |
| 0.60 | 342 (0.1430) | 0.1901 | 0.4140 | 0.2605 | 6352.42 [5430.45, 7299.49] | 0.0492 [0.0230, 0.0952] | 0.2100 [0.1328, 0.4975] | 0.7130 [0.5142, 0.8528] | FLAGGED |
| 0.65 | 256 (0.1070) | 0.2227 | 0.3631 | 0.2760 | 6264.63 [5286.37, 7236.62] | 0.0432 [0.0216, 0.0829] | 0.2403 [0.1250, 0.4934] | 0.6617 [0.4375, 0.8167] | FLAGGED |
| 0.70 | 202 (0.0844) | 0.2574 | 0.3312 | 0.2897 | 6208.19 [5254.70, 7217.97] | 0.0460 [0.0229, 0.0813] | 0.2665 [0.1350, 0.5017] | 0.5833 [0.3621, 0.7676] | FLAGGED |

*`*` marks the canonical production threshold (`0.58`).*

## 4. Per-City Selection Rate & Recall Trade-Offs at Anchor Thresholds (`0.30`, `0.50`, `0.58`, `0.65`)

| Threshold | City | Orders | Actual Cancels | Selection Rate [95% CI] | Recall / TPR [95% CI] | Precision | Cost / 1,000 INR |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.30 | Bengaluru | 518 | 33 | 0.4286 [0.3842, 0.4691] | 0.7273 [0.5555, 0.8750] | 0.1081 | 7818.53 |
| 0.30 | Delhi | 450 | 25 | 0.3778 [0.3311, 0.4222] | 0.7200 [0.5312, 0.8889] | 0.1059 | 6933.33 |
| 0.30 | Hyderabad | 426 | 29 | 0.3803 [0.3380, 0.4249] | 0.7931 [0.6364, 0.9260] | 0.1420 | 6584.51 |
| 0.30 | Mumbai | 525 | 29 | 0.4667 [0.4248, 0.5105] | 0.8276 [0.6667, 0.9583] | 0.0980 | 7457.14 |
| 0.30 | Pune | 473 | 41 | 0.4228 [0.3805, 0.4672] | 0.6585 [0.5106, 0.8000] | 0.1350 | 9038.05 |
| 0.50 | Bengaluru | 518 | 33 | 0.2181 [0.1834, 0.2548] | 0.5152 [0.3438, 0.6842] | 0.1504 | 6486.49 |
| 0.50 | Delhi | 450 | 25 | 0.1911 [0.1556, 0.2267] | 0.5600 [0.3636, 0.7500] | 0.1628 | 5333.33 |
| 0.50 | Hyderabad | 426 | 29 | 0.1854 [0.1479, 0.2230] | 0.5517 [0.3636, 0.7368] | 0.2025 | 5880.28 |
| 0.50 | Mumbai | 525 | 29 | 0.2552 [0.2171, 0.2933] | 0.6552 [0.4736, 0.8261] | 0.1418 | 5571.43 |
| 0.50 | Pune | 473 | 41 | 0.1839 [0.1501, 0.2199] | 0.4634 [0.3111, 0.6191] | 0.2184 | 7737.84 |
| **0.58** | Bengaluru | 518 | 33 | 0.1602 [0.1293, 0.1931] | 0.3636 [0.2000, 0.5429] | 0.1446 | 6920.85 |
| **0.58** | Delhi | 450 | 25 | 0.1378 [0.1067, 0.1711] | 0.5600 [0.3636, 0.7500] | 0.2258 | 4533.33 |
| **0.58** | Hyderabad | 426 | 29 | 0.1455 [0.1127, 0.1784] | 0.5172 [0.3333, 0.7083] | 0.2419 | 5598.59 |
| **0.58** | Mumbai | 525 | 29 | 0.1981 [0.1638, 0.2324] | 0.5172 [0.3333, 0.7038] | 0.1442 | 5742.86 |
| **0.58** | Pune | 473 | 41 | 0.1416 [0.1121, 0.1734] | 0.3902 [0.2444, 0.5429] | 0.2388 | 7959.83 |
| 0.65 | Bengaluru | 518 | 33 | 0.1004 [0.0753, 0.1274] | 0.2424 [0.0968, 0.4000] | 0.1538 | 7065.64 |
| 0.65 | Delhi | 450 | 25 | 0.0844 [0.0600, 0.1111] | 0.4000 [0.2083, 0.6000] | 0.2632 | 4933.33 |
| 0.65 | Hyderabad | 426 | 29 | 0.1103 [0.0822, 0.1408] | 0.3793 [0.2000, 0.5652] | 0.2340 | 6338.03 |
| 0.65 | Mumbai | 525 | 29 | 0.1276 [0.0990, 0.1543] | 0.4828 [0.2917, 0.6774] | 0.2090 | 4942.86 |
| 0.65 | Pune | 473 | 41 | 0.1099 [0.0825, 0.1374] | 0.3415 [0.2041, 0.4849] | 0.2692 | 8054.97 |

## 5. Key Findings & Responsible AI Interpretation

- **Canonical `0.58` reference point:** Overall precision `0.1905`, recall `0.4586`, F1 `0.2692`, cost `₹6183.11` per 1,000 (`95% CI [₹5311.45, ₹7067.31]`), `DPD = 0.0603` (`95% CI [0.0342, 0.1122]`), `EOD = 0.1964` (`95% CI [0.1245, 0.4787]`), and `Selection Ratio = 0.6955` (`95% CI [0.5000, 0.8079]`), matching `reports/city_fairness_metrics.csv`.
- **Fairness screening pattern across thresholds:** `9` of `10` evaluated thresholds trigger the `< 0.80` selection-ratio warning (`0.58` falls inside the flagged region; highest observed selection ratio is `0.8095` at threshold `0.30`). However, bootstrap 95% confidence intervals on selection ratio and EOD are wide due to small per-city positive counts (`25–41` cancellations per city), so point-estimate changes across adjacent thresholds should not be over-interpreted.
- **Cost vs. fairness trade-off:** Lowering the threshold from `0.58` toward `0.30–0.45` raises overall recall and shrinks relative selection-rate differences, while substantially increasing false positives (`306` at `0.58` vs. `883` at `0.30`) and overall estimated cost (lowest observed test-set cost in the sweep occurs at `0.55` with `₹5938.55/1,000`).
- **Meaning of the `0.80` screen:** Falling below `0.80` is an operational screening warning warranting city-level feature, calibration, and workload investigation; neither clearing nor failing `0.80` proves fairness or unlawful discrimination.
- **Reproducibility artefacts:** Full numeric tables are stored in `reports/partE_fairness_threshold_sensitivity_summary.csv` and `reports/partE_fairness_threshold_sensitivity_by_city.csv`.
