
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score

TRAIN_PATH = "data/train.csv"
TEST_PATH = "data/test.csv"
TARGET = "cancelled"

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

y_train = train[TARGET]
y_test = test[TARGET]

assert y_train.notna().all()
assert y_test.notna().all()
assert set(y_train.unique()).issubset({0, 1})
assert set(y_test.unique()).issubset({0, 1})

# Class counts and rates
train_counts = y_train.value_counts().sort_index()
test_counts = y_test.value_counts().sort_index()

train_rate = y_train.mean()
test_rate = y_test.mean()

# A classifier that always predicts the majority training class
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(train[[TARGET]], y_train)

dummy_predictions = dummy.predict(test[[TARGET]])
dummy_accuracy = accuracy_score(y_test, dummy_predictions)

# A no-skill Precision-Recall baseline has PR-AUC equal to
# the positive-class prevalence.
no_skill_pr_auc = train_rate

print("=" * 55)
print("CANCELLATION-RISK: CLASS IMBALANCE DIAGNOSTICS")
print("=" * 55)

print("\nTRAINING SET")
print(f"Total orders: {len(y_train)}")
print(f"Not cancelled (0): {train_counts.get(0, 0)}")
print(f"Cancelled (1):     {train_counts.get(1, 0)}")
print(f"Cancellation rate: {train_rate:.4f} ({train_rate * 100:.2f}%)")

print("\nTEST SET")
print(f"Total orders: {len(y_test)}")
print(f"Not cancelled (0): {test_counts.get(0, 0)}")
print(f"Cancelled (1):     {test_counts.get(1, 0)}")
print(f"Cancellation rate: {test_rate:.4f} ({test_rate * 100:.2f}%)")

print("\nBASELINES")
print(f"Never-cancelled dummy accuracy: {dummy_accuracy:.4f}")
print(f"No-skill PR-AUC (training prevalence): {no_skill_pr_auc:.4f}")

print("\nCLASS IMBALANCE RATIO")
negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())
print(f"Negative / positive: {negative_count / positive_count:.2f}:1")

print("\nDiagnostics completed.")
