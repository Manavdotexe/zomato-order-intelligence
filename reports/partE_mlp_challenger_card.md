Model Card — PyTorch Cancellation-Risk Challenger (Experimental)
1. Model identity
- Project: Zomato Order Intelligence Platform
- Weights artifact: models/cancel_mlp.pt
- Model family: Feed-forward PyTorch neural network
- Role: Experimental challenger to the Stage 2 XGBoost cancellation model
- Version: Project experimental artifact
- Data: Synthetic project dataset; not official Zomato data.
This artifact is a PyTorch state dictionary. The matching network architecture must be reconstructed before loading the weights. It is not the model currently served by the cancellation-risk API.
2. Intended purpose
Evaluate whether a neural-network classifier provides a useful alternative to the XGBoost cancellation-risk model under the same held-out test set and shared decision threshold.

It is intended for experimentation and model comparison, not independent production use.
3. Architecture
- Input dimension: 34
- Hidden layer 1: 64 units
- Batch normalization followed by ReLU
- Hidden layer 2: 32 units
- Batch normalization followed by ReLU
- Output: one logit
- Linear layers use He/Kaiming normal initialization.
- Verified parameter count: 4,545 (4,353 linear-layer parameters and 192 batch-normalization parameters).
4. Training configuration
Setting	Value
Optimizer	Adam
Initial learning rate	0.001
Loss	Weighted binary cross-entropy with logits
Positive class weight	14.277445
Batch size	256
Maximum epochs	60
Early-stopping patience	8
Scheduler	ReduceLROnPlateau
Scheduler monitor	Validation PR-AUC
Validation split	Stratified 20%, random state 42
Best epoch	6
Best validation PR-AUC	0.211475


The neural-network fitting subset was separated from a stratified validation subset of the training data. The Stage 2 fitted feature transformer and preprocessor were reused. As documented in the experiment report, preprocessing had been fitted on the full Part A training partition before this neural-network validation split; therefore, validation feature distribution was included in preprocessing fit, although validation labels were not used to fit preprocessing.
5. Checkpoint verification
The best checkpoint was reloaded into a freshly constructed model. The maximum absolute difference between original and reloaded validation logits was 0.000000000000, satisfying the required tolerance below 1e-6.
6. Held-out test comparison
Both models were evaluated on the same held-out test set using the Stage 2 threshold of 0.61.
Metric	PyTorch MLP	Stage 2 XGBoost
PR-AUC	0.2097	0.2178
Precision	0.1803	0.2000
Recall	0.4777	0.4076
F1	0.2618	0.2683
TN	1,894	1,979
FP	341	256
FN	82	93
TP	75	64
Cost per 1,000 orders	₹6,252.09	₹6,270.90


At the shared threshold, the MLP has higher recall and a slightly lower estimated cost (₹18.81 less per 1,000 orders). XGBoost has higher PR-AUC, precision, and F1. The cost difference is small and should not be treated as decisive evidence of superiority.

The threshold 0.61 was selected from Stage 2 out-of-fold training predictions, not tuned on the held-out test set.
7. Limitations and risks
- The experiment uses synthetic data and does not establish real-world performance.
- The MLP has lower test PR-AUC, precision, and F1 than XGBoost in this comparison.
- Its slightly lower estimated cost is based on assumed false-positive and false-negative costs.
- The validation preprocessing caveat described above should be considered when interpreting validation metrics.
- Neural-network predictions may be difficult to explain to operators compared with the project's XGBoost model, whose feature contributions were examined using SHAP.
- No production API integration or real-world validation is established for this challenger.
8. Governance recommendation
Retain this model as an experimental challenger. Do not replace the XGBoost API model based only on the small estimated cost difference. Any promotion requires a controlled evaluation, representative data, operational validation, fairness review, explainability assessment, and documented approval.
9. Reproducibility and artifacts
- Training script: scripts/partB_neural_challenger.py
- Weights: models/cancel_mlp.pt
- Epoch history: reports/partB_neural_training_history.csv
- Test comparison: reports/partB_neural_comparison.csv
- Experiment report: reports/partB_neural_challenger.md