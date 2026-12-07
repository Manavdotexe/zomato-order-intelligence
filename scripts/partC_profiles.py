
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from src.segmentation import (
    load_customer_features,
    standardise_features,
)

RANDOM_STATE = 42
CHOSEN_K = 3


def main():
    Path("reports").mkdir(exist_ok=True)

    customers, X = load_customer_features()
    scaler, X_scaled = standardise_features(X)

    # Fit the selected K-Means model
    model = KMeans(
        n_clusters=CHOSEN_K,
        init="k-means++",
        n_init=10,
        random_state=RANDOM_STATE,
    )
    labels = model.fit_predict(X_scaled)

    # Attach cluster labels to original, unscaled customer data
    segmented = customers.copy()
    segmented["segment"] = labels

    # Profile: customer count and mean of every original feature
    profile = (
        segmented.groupby("segment")
        .agg(
            customer_count=("customer_id", "count"),
            monthly_orders=("monthly_orders", "mean"),
            avg_order_value_inr=("avg_order_value_inr", "mean"),
            promo_share=("promo_share", "mean"),
            late_night_share=("late_night_share", "mean"),
        )
        .reset_index()
    )

    profile.to_csv(
        "reports/partC_segment_profiles.csv",
        index=False,
    )

    print("\nSEGMENT PROFILES — ORIGINAL FEATURE UNITS")
    print(profile.round(3).to_string(index=False))

    # PCA fitted on the four standardised behavioural features
    pca = PCA()
    pca.fit(X_scaled)

    explained = pd.DataFrame({
        "component": [
            f"PC{i + 1}" for i in range(len(pca.explained_variance_ratio_))
        ],
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_variance": pca.explained_variance_ratio_.cumsum(),
    })

    components_95 = (
        (explained["cumulative_variance"] >= 0.95)
        .to_numpy()
        .argmax() + 1
    )

    explained.to_csv(
        "reports/partC_pca_variance.csv",
        index=False,
    )

    print("\nPCA EXPLAINED VARIANCE")
    print(explained.round(6).to_string(index=False))
    print(f"\nComponents needed for 95% variance: {components_95}")

    # Transform each K-Means centroid into the first two PCA dimensions
    centroid_coordinates = pca.transform(model.cluster_centers_)

    centroid_table = pd.DataFrame({
        "segment": range(CHOSEN_K),
        "PC1": centroid_coordinates[:, 0],
        "PC2": centroid_coordinates[:, 1],
    })

    centroid_table.to_csv(
        "reports/partC_pca_centroids.csv",
        index=False,
    )

    print("\nPCA COORDINATES OF CLUSTER CENTROIDS")
    print(centroid_table.round(6).to_string(index=False))

    # Save customer-level segment assignments for later use
    segmented.to_csv(
        "data/customer_segments.csv",
        index=False,
    )

    print("\nSaved:")
    print("- reports/partC_segment_profiles.csv")
    print("- reports/partC_pca_variance.csv")
    print("- reports/partC_pca_centroids.csv")
    print("- data/customer_segments.csv")


if __name__ == "__main__":
    main()
