# Part C — Customer Intelligence, Anomaly Detection and Recommendations

## 1. Customer Segmentation

### 1.1 Objective

The objective was to identify meaningful customer groups using behavioural characteristics and develop corresponding marketing and operational strategies.

Four customer features were selected:

- `monthly_orders`
- `avg_order_value_inr`
- `promo_share`
- `late_night_share`

All four features were standardised using `StandardScaler` before clustering. K-Means was evaluated for K values from 2 to 7, using 10 initialisations and random seed 42.

### 1.2 Selecting the Number of Clusters

| K | WCSS | Dunn Index |
|---:|---:|---:|
| 2 | 3587.043 | 0.174048 |
| 3 | 900.643 | 0.334182 |
| 4 | 811.791 | 0.010842 |
| 5 | 741.751 | 0.013770 |
| 6 | 702.149 | 0.028165 |
| 7 | 667.213 | 0.028165 |

**Selected K = 3.**

WCSS decreases sharply from 3587.043 at K=2 to 900.643 at K=3, after which the reduction becomes more gradual. K=3 also achieves the highest Dunn Index (0.334182), indicating the strongest separation relative to within-cluster distances among the evaluated configurations.

Both metrics support selecting three customer segments.

*Figure 1 (generated locally at `reports/figures/partC/kmeans_elbow_and_dunn.png` via `python scripts/partC_visualisations.py`; excluded from Git via `.gitignore`):* WCSS declines sharply from `3,587.0` at `K=2` to `900.6` at `K=3` before flattening (`811.8` to `667.2`), while the Dunn Index peaks at `0.3342` at `K=3` before dropping to `0.0108–0.0282` for `K >= 4`.

### 1.3 Customer Segment Profiles

The following profiles use the original, unscaled feature values.

| Segment | Customers | Monthly Orders | Average Order Value (₹) | Promo Share | Late-Night Share |
|---|---:|---:|---:|---:|---:|
| 0 | 338 | 5.076 | 647.268 | 0.150 | 0.402 |
| 1 | 842 | 3.063 | 280.618 | 0.101 | 0.054 |
| 2 | 620 | 9.008 | 421.314 | 0.451 | 0.097 |

#### Segment 0 — Late-Night Premium Customers

- 338 customers (18.8%).
- Highest average order value.
- Highest late-night ordering share.
- Moderate monthly ordering frequency.

**Business action:** Promote premium restaurant options and late-night meal bundles during customers' active ordering periods.

#### Segment 1 — Low-Frequency Budget Customers

- 842 customers (46.8%).
- Lowest average order value.
- Lowest monthly ordering frequency.
- Relatively low promotional engagement.

**Business action:** Introduce affordable meal bundles and targeted re-engagement offers to encourage repeat ordering.

#### Segment 2 — Promotion-Responsive Regulars

- 620 customers (34.4%).
- Highest monthly ordering frequency.
- Highest promotional share.
- Moderate average order value.

**Business action:** Use personalised, time-limited promotions and loyalty rewards while monitoring discount costs.

The segment names are business interpretations of the cluster profiles; they are not labels learned by K-Means.

### 1.4 PCA Analysis

PCA was fitted on the four standardised customer features.

| Component | Explained Variance Ratio | Cumulative Variance |
|---|---:|---:|
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

Three principal components are required to explain at least 95% of the variance. The first two components explain approximately 93.87%.

#### Two-dimensional PCA cluster centroids

| Segment | PC1 | PC2 |
|---|---:|---:|
| 0 | 1.433960 | 2.230463 |
| 1 | -1.510578 | 0.039807 |
| 2 | 1.269723 | -1.270023 |

**PCA limitations:**

PCA creates linear combinations of the original features, so it may not preserve nonlinear relationships or all aspects of the original cluster structure. The first two components retain 93.87% of the variance, meaning some information is omitted, and PCA maximises variance rather than cluster separation.

*Figure 2 (generated locally at `reports/figures/partC/pca_explained_variance.png` via `python scripts/partC_visualisations.py`; excluded from Git via `.gitignore`):* `PC1` (`53.41%`) and `PC2` (`40.46%`) retain `93.87%` of variance, while adding `PC3` (`3.37%`) clears the `95%` threshold at `97.24%`.

*Figure 3 (generated locally at `reports/figures/partC/pca_customer_clusters.png` via `python scripts/partC_visualisations.py`; excluded from Git via `.gitignore`):* All `1,800` customers from `data/customer_segments.csv` projected into the `PC1–PC2` plane with exact saved centroids from `reports/partC_pca_centroids.csv` overlaid (`max abs diff = 4.441e-16`), illustrating clear spatial separation between the three segments.

---

## 2. Anomaly Detection

### 2.1 Objective and Methodology

Anomaly detection was performed on the combined Part A cleaned training and test orders.

The ground-truth anomaly labels were obtained from `anomaly_truth.csv`. Missing numeric values were imputed using the median.

Three methods were evaluated:

1. **Z-score:** Flags orders with an absolute z-score greater than 3 on `order_value_inr`.
2. **IQR:** Flags order values outside the 1.5 × IQR fences.
3. **Isolation Forest:** Uses `items`, `order_value_inr`, `distance_km`, `prep_time_min` and `rider_load`, with 100 estimators, contamination 0.01 and random seed 42.

### 2.2 Method Comparison

There were 11,960 cleaned orders and 120 ground-truth anomalies.

| Method | Flagged Orders | True Positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Z-score (|z| > 3) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR (1.5 × IQR) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation Forest (0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

The IQR fences were:

- Q1: ₹405.00
- Q3: ₹1,064.00
- IQR: ₹659.00
- Lower fence: -₹583.50
- Upper fence: ₹2,052.50

Z-score detected all 120 injected anomalies without false positives. IQR also detected all anomalies but flagged 36 additional normal orders. Isolation Forest detected 117 anomalies and produced three false positives.

### 2.3 Isolation Forest Sensitivity Analysis

Isolation Forest was evaluated at three contamination levels.

| Contamination | Flagged Orders | True Positives | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 1.000 | 0.500 | 0.6667 |
| 0.01 | 120 | 117 | 0.975 | 0.975 | 0.9750 |
| 0.02 | 240 | 120 | 0.500 | 1.000 | 0.6667 |

At 0.005 contamination, the model detects only half of the injected anomalies. At 0.02, it detects all anomalies but also flags 120 normal orders. The 0.01 setting provides the best balance, with an F1 score of 0.975.

### 2.4 Deployment Decision and Statistical Interpretation

For this synthetic dataset, the z-score method is selected because it achieved the highest F1 score of 1.000, detecting all 120 injected anomalies without false positives. Isolation Forest at 0.01 contamination was also strong (F1 0.975) and considers multiple features, making it a useful alternative for more complex anomaly patterns. A limitation of z-scores is sensitivity to skewness: extreme values can inflate the mean and standard deviation, potentially masking anomalies. This dataset has substantial raw order-value skewness (10.5778), reduced to 0.6741 after log transformation. However, the injected anomalies were still detected completely, so masking was not observed in these results.

These findings apply to the synthetic dataset and should not be interpreted as proof that univariate z-score detection will outperform multivariate methods on real-world data.

---

## 3. Item-Based Collaborative Filtering

### 3.1 Objective and Dataset

The objective was to build an item-based collaborative filtering model that predicts user ratings for restaurants and generates personalised recommendations.

The interaction dataset contained:

- Total ratings: 19,694
- Unique users: 2,996
- Unique restaurants: 80
- Missing values: 0

The interaction matrix sparsity was calculated as:

\[
\text{Sparsity} =
1 - \frac{\text{Observed Ratings}}
{\text{Possible Ratings}}
\]

There were 239,680 possible user-restaurant combinations and 19,694 observed ratings, resulting in **91.7832% sparsity**.

### 3.2 Model Methodology

The interaction data was randomly divided into 80% training and 20% testing using random seed 42.

- Training ratings: 15,755
- Testing ratings: 3,939

The recommendation model followed these steps:

1. Construct a user-restaurant rating matrix using training ratings.
2. Calculate each user's mean rating using training data only.
3. Mean-centre observed ratings by subtracting the corresponding user's mean.
4. Represent unrated entries as zero in the centred matrix.
5. Calculate item-item cosine similarity between restaurant columns.
6. Predict ratings using at most the 10 most similar positively correlated restaurants rated by the user.

The prediction formula was:

\[
\hat r_{u,i} =
\bar r_u +
\frac{
\sum_{j \in N_{u,i}} s_{i,j}(r_{u,j}-\bar r_u)
}{
\sum_{j \in N_{u,i}} |s_{i,j}|
}
\]

Here, \(s_{i,j}\) represents the cosine similarity between restaurants \(i\) and \(j\), and \(N_{u,i}\) contains up to 10 positively similar restaurants rated by user \(u\).

If no positive-similarity neighbour is available, the model falls back to the user's training mean. If a user has no training ratings, it uses the global training mean.

### 3.3 RMSE Evaluation

The model was compared against a baseline that predicts the global mean of training ratings for every test interaction.

| Model | Test RMSE |
|---|---:|
| Global Mean Baseline | 1.175105 |
| Item-Based Collaborative Filtering | 1.005450 |

The item-based model achieved a 14.44% reduction in RMSE compared with the global-mean baseline.

This indicates that item-item similarities provide useful predictive information beyond the overall average rating.

The high matrix sparsity limits the number of overlapping ratings available to estimate similarities. Consequently, some predictions rely on the user-mean fallback rather than informative item neighbours.

### 3.4 Final Top-Five Recommendations

After evaluation, the model was refitted using all available interactions. Recommendations exclude every restaurant that the user rated anywhere in the original interaction dataset.

#### User 1

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 71 | 2.469076 |
| 2 | 58 | 2.343936 |
| 3 | 56 | 2.288605 |
| 4 | 46 | 2.282392 |
| 5 | 6 | 2.278685 |

#### User 2

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 3 | 10 | 4.698831 |
| 4 | 8 | 4.680101 |
| 5 | 59 | 4.644614 |

#### User 3

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 1 | 4.000000 |
| 2 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 4 | 13 | 4.000000 |
| 5 | 14 | 4.000000 |

Recommendations are sorted by predicted rating rounded to six decimal places, with smaller restaurant IDs used to break ties.

---

## 4. Conclusion

Part C implemented three customer intelligence capabilities:

1. Customer segmentation using K-Means, with three interpretable customer groups and PCA analysis.
2. Anomaly detection using z-score, IQR and Isolation Forest, including contamination sensitivity analysis.
3. Item-based collaborative filtering, which improved test RMSE by 14.44% over the global-mean baseline.

The outputs provide a foundation for customer targeting, unusual-order monitoring and personalised restaurant recommendations.

All results are based on the provided synthetic dataset and the documented experimental procedures.