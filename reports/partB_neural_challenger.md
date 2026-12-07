# Part B — Stage 3: Neural-network challenger

## 1. Objective

Build a PyTorch neural-network challenger for the Stage 2 cancellation-risk classification task. The positive target is `cancelled=1`.

The same Part A training and test files and the fitted Stage 2 feature transformer and preprocessor were reused. The neural network was trained using a stratified 80/20 split of the training data, with random state 42.

The test set was held back until final evaluation.

## 2. Architecture

- Input dimension: 34
- Hidden layer 1: 64 units
- Batch normalisation followed by ReLU
- Hidden layer 2: 32 units
- Batch normalisation followed by ReLU
- Output: one logit
- Linear layers: He/Kaiming normal initialisation
- Output layer: no batch normalisation or ReLU

### Parameter-count verification


- Linear-layer parameters: 4,353
- Batch-normalisation parameters: 192
- Formula total: 4,545
- PyTorch total: 4,545
- Verification: PASSED


The formula-based and PyTorch parameter counts match.

## 3. Training configuration

| Setting | Value |
|---|---|
| Optimiser | Adam |
| Initial learning rate | 0.001 |
| Loss | Weighted BCE with logits |
| Positive class weight | 14.277445 |
| Batch size | 256 |
| Maximum epochs | 60 |
| Early-stopping patience | 8 |
| Scheduler | ReduceLROnPlateau |
| Scheduler monitor | Validation PR-AUC |
| Validation split | Stratified 20%, random state 42 |
| Best epoch | 6 |
| Best validation PR-AUC | 0.211475 |

The positive-class weight was calculated from the neural-network fitting subset as the number of negative examples divided by the number of positive examples.

## 4. Epoch history

|     epoch |   train_loss |   val_loss |   val_pr_auc |   learning_rate |
|----------:|-------------:|-----------:|-------------:|----------------:|
|  1.000000 |     1.374530 |   1.234496 |     0.128136 |        0.001000 |
|  2.000000 |     1.215764 |   1.174599 |     0.168700 |        0.001000 |
|  3.000000 |     1.144060 |   1.155262 |     0.179772 |        0.001000 |
|  4.000000 |     1.114018 |   1.136119 |     0.195048 |        0.001000 |
|  5.000000 |     1.073720 |   1.135876 |     0.199847 |        0.001000 |
|  6.000000 |     1.050955 |   1.131505 |     0.211475 |        0.001000 |
|  7.000000 |     1.026649 |   1.135774 |     0.204347 |        0.001000 |
|  8.000000 |     1.009387 |   1.147427 |     0.207275 |        0.001000 |
|  9.000000 |     0.989313 |   1.151920 |     0.204427 |        0.001000 |
| 10.000000 |     0.971130 |   1.162887 |     0.197041 |        0.000500 |
| 11.000000 |     0.960811 |   1.160634 |     0.195145 |        0.000500 |
| 12.000000 |     0.951101 |   1.173463 |     0.188491 |        0.000500 |
| 13.000000 |     0.943846 |   1.175916 |     0.195751 |        0.000500 |
| 14.000000 |     0.935911 |   1.180171 |     0.193399 |        0.000250 |

The learning rate column records the learning rate after the scheduler step for each epoch.

## 5. Checkpoint verification

The best checkpoint was saved to `models/cancel_mlp.pt` and loaded into a freshly constructed model.

Maximum absolute difference between original and reloaded validation logits: 0.000000000000.

The required difference was below 1e-6. Assertion passed.

## 6. Final test comparison

Both models were evaluated on the same held-out test orders using the Stage 2 threshold of 0.61.

This threshold was selected using Stage 2 out-of-fold training predictions, not the test set.

Business costs:
- False negative: ₹120
- False positive: ₹15

| model           |   threshold |   pr_auc |   precision |   recall |     f1 |   TN |   FP |   FN |   TP |   cost_inr_per_1000 |
|:----------------|------------:|---------:|------------:|---------:|-------:|-----:|-----:|-----:|-----:|--------------------:|
| PyTorch MLP     |      0.6100 |   0.2097 |      0.1803 |   0.4777 | 0.2618 | 1894 |  341 |   82 |   75 |           6252.0903 |
| Stage 2 XGBoost |      0.6100 |   0.2178 |      0.2000 |   0.4076 | 0.2683 | 1979 |  256 |   93 |   64 |           6270.9030 |

## 7. Recommendation

On the held-out test set, PyTorch MLP has the lower operating cost by ₹18.81 per 1,000 orders. Stage 2 XGBoost has the higher PR-AUC, while PyTorch MLP has the higher recall at the shared Stage 2 threshold. The neural network demonstrates a nonlinear alternative, but its added complexity should be justified by measurable operational gains. XGBoost has an interpretability advantage in this project because its feature contributions were examined using SHAP in Stage 2. Prefer the model with the lower business cost unless the other model's ranking or recall advantage is important enough to justify the additional cost. These results use synthetic data and do not establish production performance.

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
