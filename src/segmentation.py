from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


CUSTOMER_FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]


def load_customer_features(data_path="data/customers.csv"):
    """Load and validate customer behavioural features."""
    df = pd.read_csv(data_path)

    required = ["customer_id", "city"] + CUSTOMER_FEATURES
    missing_columns = set(required) - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    if df[CUSTOMER_FEATURES].isnull().any().any():
        raise ValueError("Customer features contain missing values.")

    X = df[CUSTOMER_FEATURES].astype(float)

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Customer features contain non-finite values.")

    return df, X


def compute_dunn_index(X_scaled, labels):
    """
    Dunn index = minimum inter-cluster distance /
                 maximum intra-cluster distance.

    Uses Euclidean distances between observations.
    """
    labels = np.asarray(labels)
    unique_labels = np.unique(labels)

    if len(unique_labels) < 2:
        raise ValueError("Dunn index requires at least two clusters.")

    distance_matrix = cdist(X_scaled, X_scaled, metric="euclidean")

    # Maximum distance between any two points in the same cluster.
    maximum_intra_distance = 0.0

    for cluster in unique_labels:
        indices = np.flatnonzero(labels == cluster)

        if len(indices) < 2:
            continue

        within_distances = distance_matrix[np.ix_(indices, indices)]
        maximum_intra_distance = max(
            maximum_intra_distance,
            float(within_distances.max()),
        )

    # Minimum distance between points belonging to different clusters.
    minimum_inter_distance = np.inf

    for i, cluster_a in enumerate(unique_labels):
        indices_a = np.flatnonzero(labels == cluster_a)

        for cluster_b in unique_labels[i + 1:]:
            indices_b = np.flatnonzero(labels == cluster_b)

            between_distances = distance_matrix[
                np.ix_(indices_a, indices_b)
            ]

            minimum_inter_distance = min(
                minimum_inter_distance,
                float(between_distances.min()),
            )

    if maximum_intra_distance == 0:
        return float("inf")

    return minimum_inter_distance / maximum_intra_distance


def evaluate_kmeans(X_scaled, k_values=range(2, 8)):
    """Evaluate K-Means using WCSS and Dunn index."""
    results = []

    for k in k_values:
        model = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=10,
            random_state=42,
        )

        labels = model.fit_predict(X_scaled)
        dunn = compute_dunn_index(X_scaled, labels)

        results.append({
            "k": k,
            "wcss": model.inertia_,
            "dunn_index": dunn,
        })

        print(
            f"K={k} | "
            f"WCSS={model.inertia_:.3f} | "
            f"Dunn Index={dunn:.6f}"
        )

    return pd.DataFrame(results)


def standardise_features(X):
    """Fit a scaler and transform customer features."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return scaler, X_scaled