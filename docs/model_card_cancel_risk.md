Model Card — Cancellation-Risk Classification
1. Model identity
- Project: Zomato Order Intelligence Platform
- Model artifact: models/cancel_pipeline.joblib
- Model family: XGBoost XGBClassifier
- Pipeline stages: feature engineering → preprocessing → XGBoost classifier
- Decision threshold artifact: models/cancel_threshold.json
- Selected threshold: 0.58
- Version: Project artifact version 1.0.0
- Data: Synthetic project dataset; not official Zomato data.
2. Intended purpose
Estimate the probability that an order will be cancelled. The probability and thresholded flag are intended to support operational prioritization and analysis.
3. Intended use
Appropriate project uses include:
- Prioritizing orders for a human status check or customer-support follow-up.
- Analyzing cancellation-risk patterns.
- Supporting aggregate operational planning.
The model is not intended to:
- Automatically cancel or reject orders.
- Automatically deny refunds or compensation.
- Penalize customers, restaurants, or delivery partners.
- Be the sole basis for a consequential decision.
4. Inputs and processing
The saved pipeline records this raw training-schema input:

order_id, customer_id, restaurant_id, order_ts, city, items, order_value_inr, distance_km, prep_time_min, rider_load, weather, payment_mode, promo_used, delivery_time_min, refund_issued.

The serving API constructs features from its request schema and supplies unavailable training-schema fields as missing values through the fitted pipeline. The raw schema above should not be interpreted as a list of fields all supplied by the API or all used directly by the final estimator.
5. Decision threshold
The selected threshold is 0.58.
- Threshold selection method: 5-fold stratified out-of-fold training probabilities (canonical 34-feature pipeline).
- Assumed false-negative cost: ₹120.
- Assumed false-positive cost: ₹15.
- Out-of-fold estimated cost: ₹6,200.36 per 1,000 orders.
The threshold was selected using out-of-fold training predictions, not by tuning on the held-out test set. The cost values are project assumptions, not measured business losses.
6. Evaluation
Held-out test results at threshold 0.58:
Metric	Result
PR-AUC	0.2178
Precision	0.1905
Recall	0.4586
F1	0.2692
True negatives	1,929
False positives	306
False negatives	85
True positives	72
Estimated cost per 1,000 orders	₹6,183.11


The held-out test cancellation prevalence was approximately 6.56%. Results are based on synthetic data.
7. Fairness evaluation
A city-wise audit was conducted across Bengaluru, Delhi, Hyderabad, Mumbai, and Pune using the global threshold of 0.58.

Key findings:
- Demographic parity difference across city groups: 0.0603.
- Equal opportunity difference across city groups: 0.1964.
- Selection ratio: 0.6955, below the project's 0.80 screening threshold.
- Bengaluru had the lowest observed recall (0.3636).
- Mumbai had the highest observed false-positive rate (0.1794).
These are geographic/service-group comparisons. The dataset does not contain protected demographic attributes, so this is not a complete protected-group fairness assessment. The metrics identify differences for investigation; they do not prove discrimination.
8. Limitations and known risks
- Data are synthetic and may not represent real cancellation behaviour or class prevalence.
- Precision and recall depend on the operating threshold and prevalence.
- A false positive may cause unnecessary staff intervention; a false negative may leave a potentially at-risk order without follow-up.
- City-level differences were observed and warrant investigation.
- The cost function uses assumed costs and is not validated against actual operational loss.
- The model may degrade under changes in order mix, restaurant operations, weather, customer behaviour, or platform policy.
- No real-world production validation has been established.
9. Human oversight and safeguards
- Treat the probability and flag as decision support, not an instruction.
- A flagged order may be prioritized for a human status check; it must not be automatically cancelled.
- Staff must verify current order status and relevant context before taking action.
- Do not automatically deny refunds or compensation based on the risk score.
- Escalate uncertain or high-impact cases to a human operator.
- Review city-level metrics and threshold behaviour before changing the model or threshold.
10. Monitoring and release
The project includes API prediction logging that avoids storing raw request bodies and personal/order identifiers, monitoring counters and latency summaries, and automated release gates. The offline drift comparison uses the synthetic train and test datasets; it is not a live production drift measurement.

Passing project release gates does not establish production readiness. Revalidate with representative, authorized real-world data and governance review before deployment.
11. Artifact and reproducibility
- Model: models/cancel_pipeline.joblib
- Threshold configuration: models/cancel_threshold.json
- API route: POST /predict/cancel-risk
- Legacy route: POST /predict/cancellation
- Evaluation source: Part B cancellation evaluation and Part E city-wise fairness audit.