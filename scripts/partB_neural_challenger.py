
from pathlib import Path
import copy
import json
import random

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# =========================================================
# 1. CONFIGURATION
# =========================================================

SEED = 42
BATCH_SIZE = 256
MAX_EPOCHS = 60
EARLY_STOPPING_PATIENCE = 8

ROOT = Path(".")
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"
STAGE2_PIPELINE_PATH = MODEL_DIR / "cancel_pipeline.joblib"
THRESHOLD_PATH = MODEL_DIR / "cancel_threshold.json"
NN_MODEL_PATH = MODEL_DIR / "cancel_mlp.pt"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.set_num_threads(2)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 65)
print("PART B - STAGE 3: PYTORCH NEURAL NETWORK CHALLENGER")
print("=" * 65)
print("PyTorch version:", torch.__version__)
print("Device:", device)


# =========================================================
# 2. LOAD DATA AND STAGE 2 PIPELINE
# =========================================================

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

stage2_pipeline = joblib.load(STAGE2_PIPELINE_PATH)
threshold_config = json.loads(
    THRESHOLD_PATH.read_text(encoding="utf-8")
)

stage2_threshold = float(threshold_config["threshold"])

X_train_raw = train_df.drop(columns=["cancelled"])
y_train = train_df["cancelled"].astype(int).to_numpy()

X_test_raw = test_df.drop(columns=["cancelled"])
y_test = test_df["cancelled"].astype(int).to_numpy()

# Reuse the exact fitted Stage 2 feature transformer
# and preprocessing transformer.
feature_transformer = stage2_pipeline.named_steps["features"]
preprocessor = stage2_pipeline.named_steps["preprocessor"]

X_train_features = feature_transformer.transform(X_train_raw)
X_test_features = feature_transformer.transform(X_test_raw)

X_train_processed = preprocessor.transform(X_train_features)
X_test_processed = preprocessor.transform(X_test_features)

# Convert sparse or dense output to dense NumPy arrays.
if hasattr(X_train_processed, "toarray"):
    X_train_processed = X_train_processed.toarray()

if hasattr(X_test_processed, "toarray"):
    X_test_processed = X_test_processed.toarray()

X_train_processed = np.asarray(
    X_train_processed,
    dtype=np.float32,
)

X_test_processed = np.asarray(
    X_test_processed,
    dtype=np.float32,
)

if not np.isfinite(X_train_processed).all():
    raise ValueError("Training features contain non-finite values.")

if not np.isfinite(X_test_processed).all():
    raise ValueError("Test features contain non-finite values.")

print("\nData loaded successfully")
print("Training shape:", X_train_processed.shape)
print("Test shape:", X_test_processed.shape)
print("Training cancellation rate:", y_train.mean())
print("Test cancellation rate:", y_test.mean())
print("Stage 2 threshold:", stage2_threshold)


# =========================================================
# 3. STRATIFIED TRAINING-VALIDATION SPLIT
# =========================================================

indices = np.arange(len(y_train))

fit_indices, val_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=SEED,
    stratify=y_train,
)

X_fit = X_train_processed[fit_indices]
y_fit = y_train[fit_indices]

X_val = X_train_processed[val_indices]
y_val = y_train[val_indices]

print("\nNeural network fitting rows:", len(y_fit))
print("Neural network validation rows:", len(y_val))
print("Fit cancellation rate:", y_fit.mean())
print("Validation cancellation rate:", y_val.mean())


# =========================================================
# 4. DEFINE PYTORCH MODEL
# =========================================================

class CancellationMLP(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.fc1 = nn.Linear(input_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)

        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)

        self.output = nn.Linear(32, 1)

        self.relu = nn.ReLU()

        self.initialize_weights()

    def initialize_weights(self):

        for layer in [
            self.fc1,
            self.fc2,
            self.output,
        ]:

            nn.init.kaiming_normal_(
                layer.weight,
                nonlinearity="relu",
            )

            nn.init.zeros_(layer.bias)

    def forward(self, x):

        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)

        # Output is a raw logit.
        # Sigmoid is applied only during evaluation.
        x = self.output(x)

        return x.squeeze(1)


input_dim = X_fit.shape[1]

model = CancellationMLP(input_dim).to(device)


# =========================================================
# 5. VERIFY PARAMETER COUNT
# =========================================================

linear_parameter_count = (
    input_dim * 64 + 64
    + 64 * 32 + 32
    + 32 * 1 + 1
)

batch_norm_parameter_count = (
    64 * 2
    + 32 * 2
)

formula_parameter_count = (
    linear_parameter_count
    + batch_norm_parameter_count
)

actual_parameter_count = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print("\nParameter count from formula:", formula_parameter_count)
print("Parameter count from PyTorch:", actual_parameter_count)

assert formula_parameter_count == actual_parameter_count

print("Parameter count verification: PASSED")


# =========================================================
# 6. LOSS FUNCTION AND OPTIMIZER
# =========================================================

positive_count = int((y_fit == 1).sum())
negative_count = int((y_fit == 0).sum())

positive_weight = negative_count / positive_count

pos_weight_tensor = torch.tensor(
    [positive_weight],
    dtype=torch.float32,
    device=device,
)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight_tensor,
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3,
    min_lr=0.00001,
)

print("\nPositive class weight:", positive_weight)
print("Optimizer: Adam")
print("Initial learning rate: 0.001")
print("Loss: BCEWithLogitsLoss")


# =========================================================
# 7. CREATE DATALOADER
# =========================================================

X_fit_tensor = torch.tensor(
    X_fit,
    dtype=torch.float32,
)

y_fit_tensor = torch.tensor(
    y_fit,
    dtype=torch.float32,
)

X_val_tensor = torch.tensor(
    X_val,
    dtype=torch.float32,
).to(device)

y_val_tensor = torch.tensor(
    y_val,
    dtype=torch.float32,
).to(device)

generator = torch.Generator()
generator.manual_seed(SEED)

train_dataset = TensorDataset(
    X_fit_tensor,
    y_fit_tensor,
)

# BatchNorm requires more than one observation per batch.
# Drop the final batch only if it contains exactly one row.
drop_last = (len(train_dataset) % BATCH_SIZE == 1)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=drop_last,
    generator=generator,
)


# =========================================================
# 8. VALIDATION FUNCTION
# =========================================================

def evaluate_validation(model, X, y):

    model.eval()

    with torch.no_grad():

        logits = model(X)

        probabilities = torch.sigmoid(logits)

        validation_loss = criterion(
            logits,
            y,
        ).item()

        probabilities_np = probabilities.cpu().numpy()
        y_np = y.cpu().numpy()

        validation_pr_auc = average_precision_score(
            y_np,
            probabilities_np,
        )

    return (
        validation_loss,
        validation_pr_auc,
        probabilities_np,
    )


# =========================================================
# 9. TRAINING LOOP
# =========================================================

best_val_pr_auc = -np.inf
best_epoch = 0

epochs_without_improvement = 0

best_state = None
history = []

print("\nStarting neural network training...\n")

for epoch in range(1, MAX_EPOCHS + 1):

    model.train()

    running_loss = 0.0
    processed_rows = 0

    for batch_X, batch_y in train_loader:

        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        # Step 1: zero gradients
        optimizer.zero_grad()

        # Step 2: forward pass
        logits = model(batch_X)

        # Step 3: calculate loss
        loss = criterion(logits, batch_y)

        # Step 4: backward pass
        loss.backward()

        # Step 5: update model parameters
        optimizer.step()

        batch_size = len(batch_y)

        running_loss += loss.item() * batch_size
        processed_rows += batch_size

    train_loss = running_loss / processed_rows

    # Validation uses evaluation mode and no gradients.
    val_loss, val_pr_auc, _ = evaluate_validation(
        model,
        X_val_tensor,
        y_val_tensor,
    )

    # Scheduler monitors validation PR-AUC.
    scheduler.step(val_pr_auc)

    current_lr = optimizer.param_groups[0]["lr"]

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_pr_auc": val_pr_auc,
        "learning_rate": current_lr,
    })

    print(
        f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
        f"Train loss: {train_loss:.5f} | "
        f"Val loss: {val_loss:.5f} | "
        f"Val PR-AUC: {val_pr_auc:.5f} | "
        f"LR: {current_lr:.7f}"
    )

    if val_pr_auc > best_val_pr_auc + 1e-7:

        best_val_pr_auc = val_pr_auc
        best_epoch = epoch

        epochs_without_improvement = 0

        # Preserve the best model weights.
        best_state = copy.deepcopy(model.state_dict())

        torch.save(
            best_state,
            NN_MODEL_PATH,
        )

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

        print(
            f"\nEarly stopping triggered at epoch {epoch}. "
            f"Best epoch: {best_epoch}"
        )

        break


if best_state is None:
    raise RuntimeError("Training did not produce a valid checkpoint.")

print("\nBest epoch:", best_epoch)
print("Best validation PR-AUC:", best_val_pr_auc)


# =========================================================
# 10. SAVE TRAINING HISTORY
# =========================================================

history_df = pd.DataFrame(history)

history_path = (
    REPORT_DIR / "partB_neural_training_history.csv"
)

history_df.to_csv(
    history_path,
    index=False,
)

print("Training history saved:", history_path)


# =========================================================
# 11. RESTORE BEST MODEL AND VERIFY CHECKPOINT
# =========================================================

# IMPORTANT:
# Restore the best validation checkpoint before comparing
# its predictions with the reloaded checkpoint.
model.load_state_dict(best_state)
model.eval()

reloaded_model = CancellationMLP(input_dim).to(device)

saved_state = torch.load(
    NN_MODEL_PATH,
    map_location=device,
    weights_only=True,
)

reloaded_model.load_state_dict(saved_state)
reloaded_model.eval()

with torch.no_grad():

    original_validation_logits = model(X_val_tensor)

    reloaded_validation_logits = reloaded_model(
        X_val_tensor
    )

max_logit_difference = torch.max(
    torch.abs(
        original_validation_logits
        - reloaded_validation_logits
    )
).item()

print(
    "\nCheckpoint reload maximum logit difference:",
    max_logit_difference,
)

assert max_logit_difference < 1e-6

print("Checkpoint reload assertion: PASSED")


# =========================================================
# 12. FINAL TEST PREDICTIONS
# =========================================================

# The test set is used only after training and checkpoint
# selection are complete.

X_test_tensor = torch.tensor(
    X_test_processed,
    dtype=torch.float32,
).to(device)

with torch.no_grad():

    nn_test_logits = reloaded_model(X_test_tensor)

    nn_test_probabilities = torch.sigmoid(
        nn_test_logits
    ).cpu().numpy()


# Stage 2 XGBoost predictions from the saved pipeline.
xgb_test_probabilities = stage2_pipeline.predict_proba(
    X_test_raw
)[:, 1]


# =========================================================
# 13. EVALUATION FUNCTION
# =========================================================

def evaluate_cancellation_model(
    name,
    y_true,
    probabilities,
    threshold,
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0,
    )

    pr_auc = average_precision_score(
        y_true,
        probabilities,
    )

    cost_per_1000 = (
        (120 * fn + 15 * fp)
        / len(y_true)
        * 1000
    )

    return {
        "model": name,
        "threshold": threshold,
        "pr_auc": pr_auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "cost_inr_per_1000": cost_per_1000,
    }


# Apply the same Stage 2 training-selected threshold
# to both models for a like-for-like comparison.

nn_results = evaluate_cancellation_model(
    "PyTorch MLP",
    y_test,
    nn_test_probabilities,
    stage2_threshold,
)

xgb_results = evaluate_cancellation_model(
    "Stage 2 XGBoost",
    y_test,
    xgb_test_probabilities,
    stage2_threshold,
)

comparison_df = pd.DataFrame([
    nn_results,
    xgb_results,
])

comparison_path = (
    REPORT_DIR / "partB_neural_comparison.csv"
)

comparison_df.to_csv(
    comparison_path,
    index=False,
)

print("\n" + "=" * 65)
print("FINAL TEST COMPARISON")
print("=" * 65)

print(
    comparison_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    )
)


# =========================================================
# 14. GENERATE MARKDOWN REPORT
# =========================================================

parameter_text = f"""
- Linear-layer parameters: {linear_parameter_count:,}
- Batch-normalisation parameters: {batch_norm_parameter_count:,}
- Formula total: {formula_parameter_count:,}
- PyTorch total: {actual_parameter_count:,}
- Verification: PASSED
"""

epoch_table = history_df.to_markdown(
    index=False,
    floatfmt=".6f",
)

comparison_table = comparison_df.to_markdown(
    index=False,
    floatfmt=".4f",
)

nn_cost = nn_results["cost_inr_per_1000"]
xgb_cost = xgb_results["cost_inr_per_1000"]

if nn_cost < xgb_cost:

    cost_winner = "PyTorch MLP"
    cost_difference = xgb_cost - nn_cost

else:

    cost_winner = "Stage 2 XGBoost"
    cost_difference = nn_cost - xgb_cost

if nn_results["pr_auc"] > xgb_results["pr_auc"]:
    pr_auc_winner = "PyTorch MLP"
else:
    pr_auc_winner = "Stage 2 XGBoost"

if nn_results["recall"] > xgb_results["recall"]:
    recall_winner = "PyTorch MLP"
else:
    recall_winner = "Stage 2 XGBoost"

recommendation = (
    f"On the held-out test set, {cost_winner} has the lower "
    f"operating cost by ₹{cost_difference:.2f} per 1,000 orders. "
    f"{pr_auc_winner} has the higher PR-AUC, while "
    f"{recall_winner} has the higher recall at the shared "
    f"Stage 2 threshold. The neural network demonstrates a "
    f"nonlinear alternative, but its added complexity should "
    f"be justified by measurable operational gains. XGBoost "
    f"has an interpretability advantage in this project because "
    f"its feature contributions were examined using SHAP in "
    f"Stage 2. Prefer the model with the lower business cost "
    f"unless the other model's ranking or recall advantage is "
    f"important enough to justify the additional cost. These "
    f"results use synthetic data and do not establish production "
    f"performance."
)

report = f"""# Part B — Stage 3: Neural-network challenger

## 1. Objective

Build a PyTorch neural-network challenger for the Stage 2 cancellation-risk classification task. The positive target is `cancelled=1`.

The same Part A training and test files and the fitted Stage 2 feature transformer and preprocessor were reused. The neural network was trained using a stratified 80/20 split of the training data, with random state 42.

The test set was held back until final evaluation.

## 2. Architecture

- Input dimension: {input_dim}
- Hidden layer 1: 64 units
- Batch normalisation followed by ReLU
- Hidden layer 2: 32 units
- Batch normalisation followed by ReLU
- Output: one logit
- Linear layers: He/Kaiming normal initialisation
- Output layer: no batch normalisation or ReLU

### Parameter-count verification

{parameter_text}

The formula-based and PyTorch parameter counts match.

## 3. Training configuration

| Setting | Value |
|---|---|
| Optimiser | Adam |
| Initial learning rate | 0.001 |
| Loss | Weighted BCE with logits |
| Positive class weight | {positive_weight:.6f} |
| Batch size | {BATCH_SIZE} |
| Maximum epochs | {MAX_EPOCHS} |
| Early-stopping patience | {EARLY_STOPPING_PATIENCE} |
| Scheduler | ReduceLROnPlateau |
| Scheduler monitor | Validation PR-AUC |
| Validation split | Stratified 20%, random state 42 |
| Best epoch | {best_epoch} |
| Best validation PR-AUC | {best_val_pr_auc:.6f} |

The positive-class weight was calculated from the neural-network fitting subset as the number of negative examples divided by the number of positive examples.

## 4. Epoch history

{epoch_table}

The learning rate column records the learning rate after the scheduler step for each epoch.

## 5. Checkpoint verification

The best checkpoint was saved to `models/cancel_mlp.pt` and loaded into a freshly constructed model.

Maximum absolute difference between original and reloaded validation logits: {max_logit_difference:.12f}.

The required difference was below 1e-6. Assertion passed.

## 6. Final test comparison

Both models were evaluated on the same held-out test orders using the Stage 2 threshold of {stage2_threshold:.2f}.

This threshold was selected using Stage 2 out-of-fold training predictions, not the test set.

Business costs:
- False negative: ₹120
- False positive: ₹15

{comparison_table}

## 7. Recommendation

{recommendation}

## 8. Limitations

The neural network uses the same synthetic dataset and engineered features as the Stage 2 model. Its performance may change with real-world data, changes in cancellation behaviour, or different class prevalence.

The Stage 2 fitted preprocessing was reused as required. It was fitted on the full Part A training partition before the neural-network validation split; therefore, the validation feature distribution was included in preprocessing fit, although validation labels were not used to fit preprocessing. Neural-network weights were trained only on the neural-network fitting subset.

## 9. Reproducibility and artifacts

- Training script: `scripts/partB_neural_challenger.py`
- Model weights: `models/cancel_mlp.pt`
- Epoch history: `reports/partB_neural_training_history.csv`
- Test comparison: `reports/partB_neural_comparison.csv`
- Report: `reports/partB_neural_challenger.md`

The saved file contains a PyTorch state dictionary. Reconstruct the matching architecture before loading these weights.
"""

report_path = (
    REPORT_DIR / "partB_neural_challenger.md"
)

report_path.write_text(
    report,
    encoding="utf-8",
)

print("\n" + "=" * 65)
print("STAGE 3 ARTIFACTS")
print("=" * 65)

print("Model saved:", NN_MODEL_PATH)
print("Training history:", history_path)
print("Comparison:", comparison_path)
print("Report:", report_path)

print("\nStage 3 script completed.")
