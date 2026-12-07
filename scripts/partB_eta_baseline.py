
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

TARGET = "delivery_time_min"

# Baseline prediction: training-set mean.
train_mean = train[TARGET].mean()

y_test = test[TARGET]
baseline_predictions = np.full(len(test), train_mean)

rmse = np.sqrt(mean_squared_error(y_test, baseline_predictions))
mae = mean_absolute_error(y_test, baseline_predictions)
r2 = r2_score(y_test, baseline_predictions)

print("ETA BASELINE — TEST SET")
print("-----------------------")
print(f"Training mean: {train_mean:.4f} minutes")
print(f"Test RMSE:     {rmse:.4f} minutes")
print(f"Test MAE:      {mae:.4f} minutes")
print(f"Test R²:       {r2:.4f}")
