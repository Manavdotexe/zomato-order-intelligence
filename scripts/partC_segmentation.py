from pathlib import Path

from src.segmentation import (
    load_customer_features,
    standardise_features,
    evaluate_kmeans,
)


def main():
    Path("reports").mkdir(exist_ok=True)

    # 1. Load customer data.
    customers, X = load_customer_features()

    print("Customer records:", len(customers))
    print("Features used:", X.columns.tolist())

    # 2. Standardise the four behavioural features.
    scaler, X_scaled = standardise_features(X)

    print("\nStandardisation complete.")
    print("Scaled feature means:", X_scaled.mean(axis=0).round(6))
    print("Scaled feature standard deviations:", X_scaled.std(axis=0).round(6))

    # 3. Evaluate K = 2 through 7.
    print("\nK-Means evaluation")
    metrics = evaluate_kmeans(X_scaled, range(2, 8))

    # 4. Save the metrics.
    output_path = Path("reports/partC_kmeans_metrics.csv")
    metrics.to_csv(output_path, index=False)

    print("\nEvaluation table:")
    print(metrics.to_string(index=False))

    print(f"\nMetrics saved to: {output_path}")


if __name__ == "__main__":
    main()