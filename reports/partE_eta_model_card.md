Model Card — Delivery-Time (ETA) Prediction
1. Model identity
- Project: Zomato Order Intelligence Platform
- Model artifact: models/eta_pipeline.joblib
- Model family: Lasso regression
- Regularization parameter: alpha = 0.01
- Pipeline stages: feature engineering → preprocessing → Lasso regression
- Version: Project artifact version 1.0.0
- Data: Synthetic project dataset; not official Zomato data.
2. Intended purpose
Estimate delivery time in minutes for an order using order and delivery-context information. The output is intended to support delivery-time estimation and operational analysis.
3. Intended use
Appropriate project uses include:
- Displaying an estimated delivery time as an estimate, not a guarantee.
- Supporting internal analysis of delivery-time patterns.
- Helping an operator identify orders whose predicted delivery time may warrant a status check.
The model is not intended to:
- Guarantee an exact delivery time.
- Automatically penalize, rank, or discipline delivery partners or restaurants.
- Make customer compensation or refund decisions.
- Be used as a sole basis for high-impact operational decisions.
4. Inputs and processing
The saved pipeline records the following raw training-schema columns:

order_id, customer_id, restaurant_id, order_ts, city, items, order_value_inr, distance_km, prep_time_min, rider_load, weather, payment_mode, promo_used, cancelled, refund_issued.

This list describes the pipeline's recorded input schema; it does not mean every field is available or supplied by the serving API. The API constructs model inputs from the fields in its request schema and supplies unavailable training-schema fields as missing values for the fitted preprocessing pipeline.

The API request fields are restaurant ID, order timestamp, city, item count, order value, distance, weather, payment mode, and promotion flag.
5. Evaluation
Held-out test results:
Metric	Result
MAE	4.6534 minutes
RMSE	6.1114 minutes
R²	0.8283
Mean-baseline RMSE	14.7496 minutes
RMSE improvement over baseline	58.57%


These results are from the synthetic held-out test set and should not be interpreted as real-world service performance.
6. Limitations and known risks
- Training and evaluation data are synthetic and may not represent real order patterns.
- Performance can change with city, restaurant, weather, distance, traffic, preparation time, rider availability, and shifts in operating conditions.
- The reported overall metrics can conceal differences between subgroups. The project city-wise audit found Pune had the highest observed MAE (5.0741 minutes) among the five evaluated cities.
- Prediction error is non-zero; the estimate should be presented with appropriate uncertainty and should not be treated as a promise.
- The project has not established performance on a real production dataset.
7. Fairness and monitoring
A city-wise evaluation was performed on 2,392 held-out test orders. City-level MAE ranged from 4.2584 minutes in Hyderabad to 5.0741 minutes in Pune. This is a geographic service-group assessment, not a protected-demographic fairness audit. Monitor MAE and RMSE by city and over time, and investigate persistent gaps before deployment or operational changes.
8. Human oversight
- Treat the ETA as decision support.
- Allow staff to review or override estimates when operational context indicates that the estimate is unreliable.
- Do not use the prediction alone to penalize a restaurant or delivery partner.
- Investigate repeated large errors and suspected input/data-quality issues.
9. Release and governance notes
The project includes automated release gates for positive ETA outputs and model-quality checks. Passing project gates does not establish production readiness. Revalidate on representative, authorized real-world data before any real deployment.
10. Artifact and reproducibility
- Artifact: models/eta_pipeline.joblib
- API route: POST /predict/eta
- Evaluation source: Part B ETA evaluation artifacts and report.