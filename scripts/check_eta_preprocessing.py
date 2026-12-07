
import numpy as np
import pandas as pd

from src.preprocessing import create_eta_preprocessing_pipeline


# Load training data only.
train = pd.read_csv("data/train.csv")

# Calculate frequency counts using training data only.
freq_counts = train["restaurant_id"].value_counts().to_dict()

# Build and fit preprocessing pipeline.
pipeline = create_eta_preprocessing_pipeline(freq_counts)

X = pipeline.fit_transform(train)

# Check matrix rank with intercept.
X_with_intercept = np.column_stack(
    [np.ones(X.shape[0]), X]
)

rank = np.linalg.matrix_rank(X_with_intercept)
expected_rank = X.shape[1] + 1

print("Preprocessed matrix shape:", X.shape)
print("Matrix rank:", rank)
print("Expected full rank:", expected_rank)
print("Full rank:", rank == expected_rank)

# Show feature names.
preprocessor = pipeline.named_steps["preprocessor"]
feature_names = preprocessor.get_feature_names_out()

print("\nNumber of transformed features:", len(feature_names))
print("\nFirst 20 transformed features:")
for feature in feature_names[:20]:
    print("-", feature)

# Confirm no NaN or infinite values remain.
print("\nContains NaN:", np.isnan(X).any())
print("Contains infinity:", np.isinf(X).any())
