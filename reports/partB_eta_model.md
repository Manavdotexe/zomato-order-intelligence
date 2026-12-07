# Part B â€” Stage 1: Delivery-Time Prediction (ETA Model)

## 1. Objective

The objective of this stage is to predict food delivery time in minutes using order-time information.

The target variable is `delivery_time_min`.

Model performance is evaluated primarily using Root Mean Squared Error (RMSE), measured in minutes. Mean Absolute Error (MAE) and R² are also reported.

The baseline predicts the mean delivery time from the training dataset for every test order. The final model must reduce test RMSE by at least 30% compared with this baseline.

All experiments use the synthetic dataset generated for this project. The data does not represent actual Zomato customer or operational records.

## 2. Dataset and split

The cleaned dataset was divided into training and test partitions using an 80:20 split with stratification on the cancellation target and `random_state=42`.

| Dataset | Rows |
|---|---:|
| Training | 9,568 |
| Test | 2,392 |
| Total | 11,960 |

The ETA target was not used during feature construction.

The training dataset was used for model fitting, cross-validation, feature selection and validation-based model selection. The test dataset was reserved for final evaluation of the selected model.

## 3. Baseline model

The baseline predicts the mean delivery time of the training dataset for every order.

Training mean delivery time: **53.9166 minutes**

| Metric | Baseline |
|---|---:|
| Test RMSE | 14.7496 |
| Test MAE | 11.3617 |
| Test R² | -0.0001 |

The required 30% RMSE improvement corresponds to a maximum acceptable RMSE of:

`14.7496 Ã— 0.70 = 10.3247 minutes`

The final model must achieve a test RMSE below this value.

## 4. Feature engineering

Feature engineering was implemented in `src/features.py` using the `build_features()` function.

The following features were constructed:

| Feature | Description |
|---|---|
| `hour` | Hour extracted from `order_ts` |
| `is_peak_hour` | 1 when the order hour is between 19 and 21 inclusive; otherwise 0 |
| `hour_sin` | Sine transformation of the order hour |
| `hour_cos` | Cosine transformation of the order hour |
| `restaurant_order_frequency` | Frequency of the restaurant ID in the training dataset |
| `distance_rain_interaction` | Interaction between delivery distance and rain indicator |
| `distance_band` | Distance grouped into short, medium and long categories |

Distance bands:

- Short: distance â‰¤ 3 km
- Medium: distance > 3 km and â‰¤ 7 km
- Long: distance > 7 km

Restaurant metadata was joined using `restaurant_id`, with a many-to-one validation check.

Restaurant metadata features included cuisine, rating, average preparation time and price tier.

Restaurant frequency counts were calculated only from the training dataset. Unseen restaurant IDs receive a frequency value of zero.

The cyclical hour features represent the repeating nature of time. For example, 23:00 and 00:00 are temporally close even though their numerical hour values are far apart.

### Preprocessing

The preprocessing pipeline uses:

**Numeric features**
- Median imputation
- Standard scaling

**Categorical features**
- Most-frequent imputation
- One-hot encoding
- Unknown categories ignored during transformation

For linear models, `OneHotEncoder` uses `drop="first"` to avoid redundant dummy variables.

The preprocessing pipeline is constructed using a `FunctionTransformer` as its first step, ensuring feature engineering is performed consistently during training and prediction.

## 5. Leakage prevention

The following columns were excluded from the ETA model or transformed before use.

| Column | Decision | Reason |
|---|---|---|
| `order_id` | Excluded | Unique transaction identifier |
| `customer_id` | Excluded | Customer identifier without a behaviour-based feature |
| `restaurant_id` | Transformed | Used for restaurant frequency encoding and metadata joining |
| `order_ts` | Transformed | Used to extract hour and cyclical time features |
| `prep_time_min` | Excluded | Actual order preparation duration may only be known after preparation |
| `rider_load` | Excluded | No reliable timestamp or provenance establishes availability at order time |
| `delivery_time_min` | Excluded from features | Prediction target |
| `cancelled` | Excluded | Post-order outcome |
| `refund_issued` | Excluded | Post-order outcome |

The following order-time features were retained:

- `city`
- `items`
- `order_value_inr`
- `distance_km`
- `weather`
- `payment_mode`
- `promo_used`

Restaurant-level `avg_prep_min` was retained as a historical restaurant metadata feature. It is distinct from the actual order-specific `prep_time_min`.

### Leakage demonstration

A deliberately leaky logistic-style ETA experiment was not performed; instead, the ETA feature pipeline explicitly excludes post-order and unavailable fields.

The cancellation-risk stage separately demonstrates the effect of including post-order variables in a classification model.

## 6. Full-rank verification

The linear preprocessing output was checked for full column rank with an intercept.

The transformed training design matrix had:

| Measurement | Value |
|---|---:|
| Rows | 9,568 |
| Features | 29 |
| Columns including intercept | 30 |
| Calculated matrix rank | 30 |
| Expected rank | 30 |

The assertion passed, confirming that the transformed linear design matrix was full rank with the intercept.

## 7. Linear Regression and KNN

### Linear Regression

Linear Regression was used as the first trained ETA model.

Five-fold cross-validation was performed using shuffled folds and `random_state=42`.

| Metric | Result |
|---|---:|
| Mean CV RMSE | 5.9965 |
| CV RMSE standard deviation | 0.1558 |

The three largest coefficients by absolute magnitude were:

| Feature | Coefficient |
|---|---:|
| `categorical__weather_heavy_rain` | +14.0068 |
| `numeric__distance_km` | +11.0980 |
| `categorical__weather_rain` | +5.9079 |

The numeric coefficient represents the effect of a one-standard-deviation increase because numeric features were standardized.

Categorical coefficients represent differences relative to the dropped reference category. For weather, the reference category is clear weather.

The positive coefficients indicate that heavy rain, rain and longer distances are associated with increased predicted delivery time, holding other encoded features constant.

### KNN Regression

KNN Regression was evaluated for odd values of K from 3 to 31 using five-fold cross-validation.

| K | Mean CV RMSE | Standard deviation |
|---:|---:|---:|
| 3 | 8.4376 | 0.1602 |
| 5 | 7.9595 | 0.2055 |
| 7 | 7.7978 | 0.2154 |
| 9 | 7.7295 | 0.2191 |
| 11 | 7.6840 | 0.2084 |
| 13 | 7.6794 | 0.1995 |
| 15 | **7.6770** | 0.2056 |
| 17 | 7.6798 | 0.2019 |
| 19 | 7.6955 | 0.2112 |
| 21 | 7.7002 | 0.2153 |
| 23 | 7.7166 | 0.2208 |
| 25 | 7.7312 | 0.2168 |
| 27 | 7.7436 | 0.2259 |
| 29 | 7.7675 | 0.2266 |
| 31 | 7.7783 | 0.2255 |

The best K was **15**, with a mean CV RMSE of 7.6770 minutes.

KNN performed worse than Linear Regression, indicating that the linear model captured the main relationships more effectively for this feature representation.

Full results are available in `reports/partB_knn_cv_results.csv`.

## 8. Regularisation: Ridge, Lasso and ElasticNet

Ridge, Lasso and ElasticNet were evaluated using nine logarithmically spaced alpha values between 0.0001 and 10,000.

Five-fold cross-validation was used for model selection.

### Best results

| Model | Best alpha | Mean CV RMSE | Standard deviation |
|---|---:|---:|---:|
| Lasso | 0.01 | **5.9918** | 0.1544 |
| ElasticNet | 0.001 | 5.9962 | 0.1558 |
| Ridge | 1 | 5.9965 | 0.1558 |

Lasso achieved the lowest mean cross-validation RMSE among the three regularised models.

### Lasso feature selection

At the selected alpha of 0.01, Lasso produced 7 zero coefficients out of 29. The remaining 22 coefficients were non-zero.

Features with zero coefficients:

1. `numeric__hour_sin`
2. `numeric__hour_cos`
3. `categorical__city_Mumbai`
4. `categorical__city_Pune`
5. `categorical__payment_mode_cod`
6. `categorical__payment_mode_wallet`
7. `categorical__distance_band_medium`

Lasso uses an L1 penalty, which can shrink less useful coefficients exactly to zero, effectively performing feature selection.

Ridge uses an L2 penalty, which generally shrinks coefficients toward zero without making them exactly zero.

Full regularisation results are available in `reports/partB_regularization_cv_results.csv`.

## 9. Fixed ETA validation split

A single validation split was defined and reused for the model comparisons and tuning experiments.

```python
train_test_split(
    train,
    test_size=0.2,
    random_state=42
)
```

| Partition | Rows |
|---|---:|
| ETA model fitting partition | 7,654 |
| ETA validation partition | 1,914 |
| Final test partition | 2,392 |

The final test partition was not used for hyperparameter selection.

## 10. Random Forest Regression

Random Forest Regression was trained with out-of-bag evaluation enabled.

Initial configuration:

- `n_estimators=500`
- `max_features=1`
- `min_samples_leaf=2`
- `random_state=42`
- `oob_score=True`

### Performance

| Metric | Result |
|---|---:|
| OOB R² | 0.8085 |
| Validation R² | 0.8058 |
| Validation RMSE | 6.3055 |
| Validation MAE | 4.8836 |
| Test R² | **0.8060** |
| Test RMSE | 6.4959 |
| Test MAE | 4.9677 |

The Random Forest model achieved substantially better validation performance than the baseline. Its supplementary test evaluation, using the model fitted on the 80% training-fit partition, produced an R² of 0.8060, RMSE of 6.4959 minutes and MAE of 4.9677 minutes. Random Forest was not selected as the final ETA model; Lasso was selected using validation performance. Its supplementary test evaluation, using the model fitted on the 80% training-fit partition, produced an R² of 0.8060, RMSE of 6.4959 minutes and MAE of 4.9677 minutes. Random Forest was not selected as the final ETA model; Lasso was selected using validation performance.

### Feature importance

Impurity-based feature importance:

| Feature | Importance |
|---|---:|
| `distance_km` | 0.6440 |
| `avg_prep_min` | 0.1314 |
| `distance_rain_interaction` | 0.0670 |
| `is_peak_hour` | 0.0240 |
| `order_value_inr` | 0.0215 |

Permutation importance on the validation data:

| Feature | Mean importance | Standard deviation |
|---|---:|---:|
| `distance_km` | 10.2865 | 0.1160 |
| `restaurant_id` | 2.8146 | 0.0880 |
| `weather` | 2.3002 | 0.0825 |
| `order_ts` | 0.8683 | 0.0660 |
| `city` | 0.0123 | 0.0083 |

Permutation importance was calculated on raw input columns, whereas impurity importance was calculated on the transformed feature representation. The two rankings therefore do not have identical feature definitions.

Distance was the most influential feature in both analyses.

The permutation importance result for `restaurant_id` reflects the information contributed through the restaurant frequency and metadata transformations.

Reports:
- `reports/partB_rf_impurity_importance.csv`
- `reports/partB_rf_permutation_importance.csv`

## 11. XGBoost Regression

XGBoost was trained using early stopping on the fixed ETA validation split.

Initial configuration:

- `n_estimators=1500`
- `learning_rate=0.03`
- `max_depth=5`
- `min_child_weight=3`
- `subsample=0.85`
- `colsample_bytree=0.85`
- `reg_lambda=1`
- `objective="reg:squarederror"`
- `eval_metric="rmse"`
- `early_stopping_rounds=50`
- `tree_method="hist"`
- `random_state=42`

### Performance

| Metric | Result |
|---|---:|
| Best iteration | 207 |
| Validation RMSE | 6.1127 |
| Validation MAE | 4.6852 |
| Validation R² | 0.8175 |

The model converged before the maximum estimator count through early stopping.

Feature importance is available in `reports/partB_xgboost_importance.csv`.

## 12. Hyperparameter tuning

Two tuning strategies were used.

### Random Forest Grid Search

An exhaustive grid search evaluated eight parameter configurations.

Best configuration:

```json
{
  "max_features": 0.7,
  "min_samples_leaf": 2,
  "n_estimators": 500
}
```

| Metric | Result |
|---|---:|
| Best CV RMSE | 6.3757 |
| Validation RMSE | 6.2748 |
| Validation MAE | 4.8569 |
| Validation R² | 0.8077 |

### XGBoost Randomized Search

A randomized search evaluated 20 parameter configurations.

Best configuration:

```json
{
  "colsample_bytree": 0.9499584735,
  "learning_rate": 0.0283618587,
  "max_depth": 2,
  "min_child_weight": 4,
  "n_estimators": 761,
  "reg_lambda": 2.1137059441,
  "subsample": 0.7935133228
}
```

| Metric | Result |
|---|---:|
| Best CV RMSE | 6.0814 |
| Validation RMSE | 6.0636 |
| Validation MAE | 4.6363 |
| Validation R² | 0.8204 |

### Validation comparison

| Model | Validation RMSE | Validation MAE | Validation R² |
|---|---:|---:|---:|
| Lasso | **6.0153** | 4.5934 | 0.8233 |
| Tuned XGBoost | 6.0636 | 4.6363 | 0.8204 |
| Tuned Random Forest | 6.2748 | 4.8569 | 0.8077 |

Lasso achieved the lowest validation RMSE and was selected as the final ETA model.

The difference between Lasso and tuned XGBoost was small, but the selection was made using the validation RMSE rather than the test set.

Reports:
- `reports/partB_hyperparameter_search_results.csv`
- `reports/partB_tuned_validation_results.csv`

## 13. Experiment tracking

All experiment results were recorded in `experiments/experiment_log.csv`.

The experiment log contains:

- `run_id`
- `model`
- `data_version`
- `params_json`
- `cv_rmse_mean`
- `cv_rmse_std`
- `val_rmse`
- `test_rmse`
- `test_mae`
- `test_r2`
- `notes`

A total of **49 experiment runs** were recorded, with 49 unique run IDs.

The SHA256 data version used across the experiments was:

```text
4fd988d40911e6051a4143e86d8c13acc902862ad753d0a82a430679a7f59559
```

The experiment log contains exactly one final evaluation row. Test metrics are blank for the non-final experiment rows.

The final selected model was Lasso with alpha 0.01.

## 14. Final model evaluation

The selected Lasso pipeline was trained on the complete training partition of 9,568 rows.

The test partition was evaluated once after model selection.

### Final test performance

<|end|>
| Metric | Final Lasso |
|---|---:|
| Test RMSE | **6.1114 minutes** |
| Test MAE | **4.6534 minutes** |
| Test R² | **0.8283** |

### Baseline comparison

| Metric | Baseline | Final Lasso |
|---|---:|---:|
| Test RMSE | 14.7496 | 6.1114 |
| Test MAE | 11.3617 | 4.6534 |
| Test R² | -0.0001 | 0.8283 |

RMSE improvement:

```text
((14.7496 - 6.1114) / 14.7496) Ã— 100
= 58.57%
```

The final model reduced test RMSE by **58.57%**, exceeding the required 30% improvement.

The target RMSE was 10.3247 minutes, while the final model achieved 6.1114 minutes.

Therefore, the final ETA model passed the required baseline improvement criterion.

## 15. Residual analysis

Residuals were calculated as:

```text
Residual = Actual delivery time - Predicted delivery time
```

### Overall residual statistics

| Metric | Result |
|---|---:|
| Mean residual | 0.0086 |
| Residual standard deviation | 6.1127 |
| Test RMSE | 6.1114 |

The mean residual is close to zero, indicating little overall systematic overprediction or underprediction.

### RMSE by city

| City | Test RMSE |
|---|---:|
| Bengaluru | 5.864 |
| Delhi | 5.966 |
| Hyderabad | 5.891 |
| Mumbai | 6.101 |
| Pune | 6.692 |

The model achieved relatively consistent performance across cities, although Pune had the highest city-level RMSE.

### RMSE by distance band

| Distance band | Distance range | Test orders | RMSE |
|---|---|---:|---:|
| Short | â‰¤ 3 km | 950 | 5.072 |
| Medium | > 3 km and â‰¤ 7 km | 1,021 | 5.503 |
| Long | > 7 km | 330 | 6.839 |

Error increased across the distance bands. Longer delivery distances were associated with higher prediction error.

### Missing-distance orders

There were 91 test orders with missing distance values.

| Metric | Result |
|---|---:|
| Number of orders | 91 |
| RMSE | 14.272 |
| MAE | 10.416 |
| Mean residual | 1.263 |
| Residual standard deviation | 14.295 |

The missing-distance group had substantially higher prediction error than the overall test population.

This suggests that distance information is important for accurate ETA prediction and that missing-distance orders require additional attention.

Detailed residual outputs are available in:
- `reports/partB_eta_residual_analysis.csv`
- `reports/partB_eta_test_predictions.csv`

## 16. Saved model artifact

The final model was saved as:

```text
models/eta_pipeline.joblib
```

| Property | Value |
|---|---|
| Model | Lasso regression pipeline |
| Selected alpha | 0.01 |
| File size | 0.0077 MB |
| SHA256 | `ac958c6d6cdd1535d5a97d66896ef4d887c119395994fa90271f40733df48c62` |

The artifact includes the feature engineering and preprocessing pipeline followed by the fitted Lasso model.

### Save and reload verification

The saved pipeline was reloaded and used to predict five test rows.

The predictions from the original and reloaded pipeline were identical.

Maximum absolute prediction difference:

```text
0.0
```

The artifact verification assertion passed.

Verification script:

```text
scripts/verify_eta_artifact.py
```

## 17. Limitations

1. The dataset is synthetic and may not represent real-world delivery operations.
2. The model depends strongly on delivery distance. Missing distance values substantially reduce prediction accuracy.
3. Weather, traffic and restaurant preparation conditions can change after an order is placed.
4. The available features cannot capture every operational factor, such as real-time traffic conditions, rider availability or unexpected restaurant delays.
5. Historical restaurant averages may not reflect the preparation time of an individual order.
6. The model's performance on synthetic test data does not guarantee equivalent performance on live production data.
7. ETA predictions should be treated as estimates rather than guaranteed delivery times.

## 18. Conclusion

The ETA prediction stage compared a baseline, Linear Regression, KNN, Ridge, Lasso, ElasticNet, Random Forest and XGBoost models.

Lasso with alpha 0.01 achieved the best validation RMSE of 6.0153 minutes and was selected as the final model.

On the held-out test dataset, the final model achieved:

- RMSE: 6.1114 minutes
- MAE: 4.6534 minutes
- R²: 0.8283
- Baseline RMSE improvement: 58.57%

The model exceeded the required 30% improvement over the baseline.

The final pipeline was saved, reloaded and successfully verified.

**Final outcome: ETA model meets the required baseline improvement criterion.**