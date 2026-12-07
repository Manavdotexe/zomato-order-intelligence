
import numpy as np
import pandas as pd

from sklearn.linear_model import Lasso
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocessing import create_eta_preprocessing_pipeline


train = pd.read_csv("data/train.csv")

TARGET = "delivery_time_min"

X = train.drop(columns=[TARGET])
y = train[TARGET]

# Exactly the same split as Random Forest.
X_fit, X_val, y_fit, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Frequency counts from fitting data only.
freq_counts = X_fit["restaurant_id"].value_counts().to_dict()

preprocessing = create_eta_preprocessing_pipeline(freq_counts)

pipeline = Pipeline(
    steps=[
        *preprocessing.steps,
        ("model", Lasso(alpha=0.01, max_iter=100000))
    ]
)

print("Training Lasso on fixed 80/20 split...")

pipeline.fit(X_fit, y_fit)

predictions = pipeline.predict(X_val)

rmse = np.sqrt(mean_squared_error(y_val, predictions))
mae = mean_absolute_error(y_val, predictions)
r2 = r2_score(y_val, predictions)

print("\nLASSO — FIXED VALIDATION SET")
print("----------------------------")
print(f"Validation RMSE: {rmse:.4f} minutes")
print(f"Validation MAE:  {mae:.4f} minutes")
print(f"Validation R²:   {r2:.4f}")
