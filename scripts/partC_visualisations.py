"""Generate reproducible Part C customer-intelligence visualisations."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.segmentation import CUSTOMER_FEATURES, standardise_features

KMEANS_METRICS_PATH = ROOT / "reports" / "partC_kmeans_metrics.csv"
PCA_VARIANCE_PATH = ROOT / "reports" / "partC_pca_variance.csv"
PCA_CENTROIDS_PATH = ROOT / "reports" / "partC_pca_centroids.csv"
SEGMENTS_PATH = ROOT / "data" / "customer_segments.csv"
FIG_DIR = ROOT / "reports" / "figures" / "partC"
DPI = 180

SEGMENT_LABELS = {
    0: "Segment 0: Late-Night Premium (n=338)",
    1: "Segment 1: Low-Frequency Budget (n=842)",
    2: "Segment 2: Promo-Responsive Regulars (n=620)",
}
SEGMENT_COLORS = {
    0: "#805AD5",
    1: "#3182CE",
    2: "#DD6B20",
}


def load_validated_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and validate saved Part C outputs and cluster assignments."""
    required_paths = [
        KMEANS_METRICS_PATH,
        PCA_VARIANCE_PATH,
        PCA_CENTROIDS_PATH,
        SEGMENTS_PATH,
    ]
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing required Part C input file: {path}")

    kmeans_df = pd.read_csv(KMEANS_METRICS_PATH)
    pca_var_df = pd.read_csv(PCA_VARIANCE_PATH)
    centroids_df = pd.read_csv(PCA_CENTROIDS_PATH)
    segments_df = pd.read_csv(SEGMENTS_PATH)

    if not {"k", "wcss", "dunn_index"}.issubset(kmeans_df.columns):
        raise ValueError(f"Invalid columns in {KMEANS_METRICS_PATH}")
    if not {"component", "explained_variance_ratio", "cumulative_variance"}.issubset(
        pca_var_df.columns
    ):
        raise ValueError(f"Invalid columns in {PCA_VARIANCE_PATH}")
    if not {"segment", "PC1", "PC2"}.issubset(centroids_df.columns):
        raise ValueError(f"Invalid columns in {PCA_CENTROIDS_PATH}")

    required_seg_cols = set(["customer_id", "segment"] + CUSTOMER_FEATURES)
    if not required_seg_cols.issubset(segments_df.columns):
        raise ValueError(f"Invalid columns in {SEGMENTS_PATH}")

    if any(df.empty for df in (kmeans_df, pca_var_df, centroids_df, segments_df)):
        raise ValueError("Part C visualisation input tables must not be empty.")

    return kmeans_df, pca_var_df, centroids_df, segments_df


def plot_kmeans_elbow_and_dunn(kmeans_df: pd.DataFrame, out_path: Path) -> None:
    """Plot WCSS elbow and Dunn Index across K=2..7 highlighting chosen K=3."""
    ordered = kmeans_df.sort_values("k")
    k_vals = ordered["k"].to_numpy(dtype=int)
    wcss = ordered["wcss"].to_numpy(dtype=float)
    dunn = ordered["dunn_index"].to_numpy(dtype=float)

    chosen_row = ordered[ordered["k"] == 3]
    if chosen_row.empty:
        raise ValueError("K=3 row missing from partC_kmeans_metrics.csv")
    k3_wcss = float(chosen_row.iloc[0]["wcss"])
    k3_dunn = float(chosen_row.iloc[0]["dunn_index"])

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=DPI)

    axes[0].plot(k_vals, wcss, marker="o", color="#2B6CB0", linewidth=2.0)
    axes[0].scatter([3], [k3_wcss], color="#C53030", s=90, zorder=5, label="Selected K=3")
    axes[0].axvline(3, color="#C53030", linestyle="--", alpha=0.55)
    axes[0].annotate(
        f"K=3\nWCSS={k3_wcss:.1f}",
        xy=(3, k3_wcss),
        xytext=(3.45, k3_wcss + 450),
        arrowprops={"arrowstyle": "->", "color": "#C53030"},
        fontsize=9,
    )
    axes[0].set_title("K-Means Elbow Curve (WCSS vs. K)", fontsize=11.5)
    axes[0].set_xlabel("Number of Clusters (K)", fontsize=10)
    axes[0].set_ylabel("Within-Cluster Sum of Squares (WCSS)", fontsize=10)
    axes[0].set_xticks(k_vals)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=9)

    axes[1].plot(k_vals, dunn, marker="s", color="#2F855A", linewidth=2.0)
    axes[1].scatter([3], [k3_dunn], color="#C53030", s=90, zorder=5, label="Selected K=3")
    axes[1].axvline(3, color="#C53030", linestyle="--", alpha=0.55)
    axes[1].annotate(
        f"Peak Dunn = {k3_dunn:.4f}",
        xy=(3, k3_dunn),
        xytext=(3.45, k3_dunn - 0.03),
        arrowprops={"arrowstyle": "->", "color": "#C53030"},
        fontsize=9,
    )
    axes[1].set_title("Cluster Separation (Dunn Index vs. K)", fontsize=11.5)
    axes[1].set_xlabel("Number of Clusters (K)", fontsize=10)
    axes[1].set_ylabel("Dunn Index", fontsize=10)
    axes[1].set_xticks(k_vals)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=9)

    fig.suptitle(
        "K-Means Cluster Selection Diagnostics (K=2 through K=7)",
        fontsize=12.5,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_pca_explained_variance(pca_var_df: pd.DataFrame, out_path: Path) -> None:
    """Plot per-component and cumulative PCA variance with 95% threshold line."""
    components = pca_var_df["component"].astype(str).tolist()
    indiv = pca_var_df["explained_variance_ratio"].to_numpy(dtype=float) * 100.0
    cum = pca_var_df["cumulative_variance"].to_numpy(dtype=float) * 100.0
    x = np.arange(len(components))

    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=DPI)
    bars = ax.bar(
        x,
        indiv,
        width=0.5,
        color="#4299E1",
        alpha=0.85,
        label="Individual Variance (%)",
    )
    ax.plot(
        x,
        cum,
        marker="o",
        color="#1A202C",
        linewidth=2.2,
        label="Cumulative Variance (%)",
    )
    ax.axhline(
        95.0,
        color="#C53030",
        linestyle="--",
        linewidth=1.8,
        label="95% Threshold (3 components = 97.24%)",
    )

    for idx, bar in enumerate(bars):
        # Put individual percentage inside tall bars to avoid colliding with the cumulative line.
        if indiv[idx] > 12.0:
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() / 2.0,
                f"{indiv[idx]:.2f}%",
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
                fontsize=9.0,
            )
        else:
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.5,
                f"{indiv[idx]:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        ax.text(
            x[idx],
            cum[idx] + 2.5,
            f"{cum[idx]:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_title(
        "PCA Explained Variance Across Standardised Customer Features",
        fontsize=12,
        pad=10,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(components, fontsize=10)
    ax.set_xlabel("Principal Component", fontsize=10.5)
    ax.set_ylabel("Variance Explained (%)", fontsize=10.5)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="center right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_pca_customer_clusters(
    segments_df: pd.DataFrame,
    pca_var_df: pd.DataFrame,
    centroids_df: pd.DataFrame,
    out_path: Path,
) -> float:
    """
    Plot customers in the saved PCA coordinate system coloured by existing segments.

    Preserves existing segment assignments from data/customer_segments.csv and verifies
    exact numerical agreement against saved centroids in reports/partC_pca_centroids.csv.
    """
    X = segments_df[CUSTOMER_FEATURES].astype(float)
    _, X_scaled = standardise_features(X)

    # Apply the exact deterministic PCA projection used in partC_profiles.py
    # without altering or refitting cluster assignments.
    pca = PCA()
    coords = pca.fit_transform(X_scaled)[:, :2]

    # Verify coordinate system matches saved variance & centroid artifacts.
    saved_var = pca_var_df["explained_variance_ratio"].to_numpy(dtype=float)
    if not np.allclose(pca.explained_variance_ratio_, saved_var, atol=1e-9):
        raise RuntimeError(
            "Computed PCA explained variance diverges from saved partC_pca_variance.csv"
        )

    plot_df = segments_df[["customer_id", "segment"]].copy()
    plot_df["PC1"] = coords[:, 0]
    plot_df["PC2"] = coords[:, 1]

    saved_centroids = centroids_df.sort_values("segment").reset_index(drop=True)
    computed_means = (
        plot_df.groupby("segment")[["PC1", "PC2"]]
        .mean()
        .sort_index()
        .to_numpy(dtype=float)
    )
    max_centroid_diff = float(
        np.max(
            np.abs(
                computed_means
                - saved_centroids[["PC1", "PC2"]].to_numpy(dtype=float)
            )
        )
    )
    if max_centroid_diff > 1e-9:
        raise RuntimeError(
            f"Customer PCA cluster means diverge from saved centroids by {max_centroid_diff:.3e}"
        )

    pc1_pct = float(saved_var[0]) * 100.0
    pc2_pct = float(saved_var[1]) * 100.0
    cum_2_pct = pc1_pct + pc2_pct

    fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=DPI)
    for seg_id in sorted(SEGMENT_LABELS.keys()):
        sub = plot_df[plot_df["segment"] == seg_id]
        ax.scatter(
            sub["PC1"],
            sub["PC2"],
            s=20,
            alpha=0.65,
            color=SEGMENT_COLORS[seg_id],
            edgecolors="none",
            label=SEGMENT_LABELS[seg_id],
        )

    # Overlay exact saved PCA centroids.
    ax.scatter(
        saved_centroids["PC1"],
        saved_centroids["PC2"],
        marker="X",
        s=190,
        color="#1A202C",
        edgecolors="white",
        linewidths=1.4,
        zorder=10,
        label="Saved Cluster Centroids",
    )
    for _, crow in saved_centroids.iterrows():
        seg_id = int(crow["segment"])
        ax.annotate(
            f"C{seg_id} ({crow['PC1']:.2f}, {crow['PC2']:.2f})",
            xy=(float(crow["PC1"]), float(crow["PC2"])),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=8.8,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "alpha": 0.85, "ec": "#CBD5E0"},
        )

    ax.set_title(
        f"Customer Segments in 2D PCA Projection (n={len(plot_df):,}, "
        f"{cum_2_pct:.2f}% Variance Retained)",
        fontsize=12,
        pad=10,
    )
    ax.set_xlabel(f"PC1 ({pc1_pct:.2f}% variance)", fontsize=10.5)
    ax.set_ylabel(f"PC2 ({pc2_pct:.2f}% variance)", fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=8.8, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return max_centroid_diff


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    kmeans_df, pca_var_df, centroids_df, segments_df = load_validated_inputs()

    outputs = [
        FIG_DIR / "kmeans_elbow_and_dunn.png",
        FIG_DIR / "pca_explained_variance.png",
        FIG_DIR / "pca_customer_clusters.png",
    ]

    plot_kmeans_elbow_and_dunn(kmeans_df, outputs[0])
    plot_pca_explained_variance(pca_var_df, outputs[1])
    max_diff = plot_pca_customer_clusters(
        segments_df,
        pca_var_df,
        centroids_df,
        outputs[2],
    )
    print(f"Verified PCA cluster means vs saved centroids: max_abs_diff={max_diff:.3e}")

    for path in outputs:
        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(f"Failed to write non-empty figure: {path}")
        print(f"Generated: {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
