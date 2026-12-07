
import numpy as np
import pandas as pd
import joblib

MODEL_PATH = "models/eta_pipeline.joblib"

model = joblib.load(MODEL_PATH)

test = pd.read_csv("data/test.csv")

X_test = test.drop(columns=["delivery_time_min"])

# Predict five rows using the saved artifact.
predictions = model.predict(X_test.iloc[:5])

# Compare against the predictions saved during final evaluation.
saved = pd.read_csv("reports/partB_eta_test_predictions.csv")
expected = saved["predicted"].iloc[:5].to_numpy()

print("LOADED MODEL SUCCESSFULLY")
print("Five predictions:", predictions)

max_difference = np.max(np.abs(predictions - expected))

print("Maximum prediction difference:", max_difference)

assert np.all(np.isfinite(predictions))
assert np.allclose(predictions, expected, rtol=0, atol=1e-9)

print("\nPASS: Saved model reproduces all five predictions.")
