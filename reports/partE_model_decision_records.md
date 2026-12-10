# Model Decision Records

## 1. ETA Prediction — Lasso Regression

**Decision:** Select the Lasso regression pipeline as the ETA prediction model.

**Evidence:**
- Test RMSE: 6.1114 minutes.
- Test MAE: 4.6534 minutes.
- Test R²: 0.8283.
- Mean baseline RMSE: 14.7496 minutes.
- RMSE improvement over baseline: 58.57%.

**Rationale:** The selected pipeline provides substantially lower prediction error than the mean baseline on the held-out test set. It is also a relatively simple model that can be inspected and maintained.

**Limitations:** ETA errors may vary across cities and operating conditions. The model is evaluated on synthetic data and should not be treated as validated for real-world delivery operations.

**Review trigger:** Re-evaluate if monitoring shows sustained deterioration in prediction error or material changes in input distributions.

## 2. Cancellation Risk — XGBoost Classifier

**Decision:** Select the XGBoost cancellation classifier as the primary cancellation-risk model. Retain the MLP as an experimental challenger, not the production default.

**Evidence:**

| Metric | XGBoost | MLP |
|---|---:|---:|
| PR-AUC | 0.2178 | 0.2097 |
| Precision | 0.1905 | 0.1653 |
| Recall | 0.4586 | 0.5287 |
| F1 | 0.2692 | 0.2519 |
| Estimated cost per 1,000 | ₹6,183.11 | ₹6,339.88 |

**Rationale:** XGBoost has higher PR-AUC, precision, F1, and lower estimated cost (by ₹156.77 per 1,000 predictions under the assumed cost settings) on the held-out test set. The MLP has higher recall, but its higher false-positive volume increases operating cost. The evidence does not establish a reason to replace XGBoost.

**Limitations:** Cancellation is a minority class. Precision is low, and predictions should not be treated as certainty that an order will cancel. Evaluation uses synthetic data.

**Review trigger:** Reassess if cancellation prevalence, model performance, or the business costs of false positives and false negatives change.

## 3. Cancellation Threshold — 0.58

**Decision:** Use a probability threshold of 0.58 for the current cancellation-risk classification.

**Evidence:**
- Selected using five-fold stratified out-of-fold training predictions from the canonical 34-feature XGBoost pipeline.
- Assumed false-negative cost: ₹120.
- Assumed false-positive cost: ₹15.
- Estimated out-of-fold cost: ₹6,200.36 per 1,000 predictions.

**Rationale:** The threshold was selected using an explicit cost-sensitive procedure rather than defaulting to 0.50. The threshold reflects the stated relative costs of missed cancellations and unnecessary risk flags.

**Limitations:** The cost assumptions are project assumptions, not verified business costs. The threshold requires recalibration with representative real-world data and stakeholder input before operational use.

**Review trigger:** Revisit the threshold when cost assumptions, cancellation prevalence, or the distribution of predicted probabilities materially changes.

## Overall decision

These decisions are appropriate for the capstone's synthetic-data evaluation. They do not establish production readiness. Real-world deployment would require validation on representative operational data, privacy and security review, monitoring, and human oversight.