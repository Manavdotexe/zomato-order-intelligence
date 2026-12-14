"""Generate reproducible Part A EDA visualisations from actual training datasets."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRAIN_ENRICHED_PATH = ROOT / "data" / "train_enriched.csv"
CITY_WEATHER_PATH = ROOT / "reports" / "partA_city_weather_aggregation.csv"
FIG_DIR = ROOT / "reports" / "figures" / "partA"
DPI = 180

EXCLUDED_NUMERIC_COLUMNS = {
    "order_id",
    "customer_id",
    "restaurant_id",
    "cancelled",
    "refund_issued",
    "is_value_outlier",
    "_merge_restaurant",
    "_merge_customer",
}


def load_validated_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate Part A datasets without mutating source files."""
    if not TRAIN_ENRICHED_PATH.exists():
        raise FileNotFoundError(
            f"Missing Part A enriched training data: {TRAIN_ENRICHED_PATH}"
        )
    if not CITY_WEATHER_PATH.exists():
        raise FileNotFoundError(
            f"Missing Part A aggregation report: {CITY_WEATHER_PATH}"
        )

    df = pd.read_csv(TRAIN_ENRICHED_PATH)
    agg = pd.read_csv(CITY_WEATHER_PATH)

    required_train_cols = {
        "delivery_time_min",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "avg_prep_min",
    }
    missing_train = sorted(required_train_cols - set(df.columns))
    if missing_train:
        raise ValueError(
            f"{TRAIN_ENRICHED_PATH} missing required columns: {missing_train}"
        )

    required_agg_cols = {
        "city",
        "weather",
        "mean_delivery_time",
        "order_count",
        "cancellation_rate",
    }
    missing_agg = sorted(required_agg_cols - set(agg.columns))
    if missing_agg:
        raise ValueError(
            f"{CITY_WEATHER_PATH} missing required columns: {missing_agg}"
        )

    if df.empty or agg.empty:
        raise ValueError("Part A visualisation inputs must not be empty.")

    return df, agg


def plot_delivery_time_distribution(df: pd.DataFrame, out_path: Path) -> None:
    """Plot delivery-time histogram with mean and median markers."""
    values = df["delivery_time_min"].dropna().to_numpy(dtype=float)
    mean_val = float(np.mean(values))
    median_val = float(np.median(values))
    skew_val = float(pd.Series(values).skew())

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=DPI)
    ax.hist(values, bins=35, color="#2B6CB0", edgecolor="white", alpha=0.88)
    ax.axvline(
        mean_val,
        color="#C53030",
        linestyle="--",
        linewidth=2.0,
        label=f"Mean = {mean_val:.2f} min",
    )
    ax.axvline(
        median_val,
        color="#2F855A",
        linestyle=":",
        linewidth=2.2,
        label=f"Median = {median_val:.2f} min",
    )
    ax.set_title(
        f"Delivery Time Distribution (Training Set, n={len(values):,}, skew={skew_val:.4f})",
        fontsize=12,
        pad=10,
    )
    ax.set_xlabel("Delivery Time (minutes)", fontsize=10.5)
    ax.set_ylabel("Order Count", fontsize=10.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_order_value_log_comparison(df: pd.DataFrame, out_path: Path) -> None:
    """Plot side-by-side raw and log1p-transformed order values."""
    raw_vals = df["order_value_inr"].dropna().to_numpy(dtype=float)
    if (raw_vals < 0).any():
        raise ValueError("order_value_inr contains negative values before log1p.")

    log_vals = np.log1p(raw_vals)
    raw_skew = float(pd.Series(raw_vals).skew())
    log_skew = float(pd.Series(log_vals).skew())

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=DPI)

    axes[0].hist(raw_vals, bins=40, color="#DD6B20", edgecolor="white", alpha=0.9)
    axes[0].axvline(
        float(np.mean(raw_vals)),
        color="#1A202C",
        linestyle="--",
        linewidth=1.8,
        label=f"Mean = INR {np.mean(raw_vals):.1f}",
    )
    axes[0].axvline(
        float(np.median(raw_vals)),
        color="#2B6CB0",
        linestyle=":",
        linewidth=2.0,
        label=f"Median = INR {np.median(raw_vals):.1f}",
    )
    axes[0].set_title(f"Raw Order Value (skew = {raw_skew:.4f})", fontsize=11)
    axes[0].set_xlabel("Order Value (INR)", fontsize=10)
    axes[0].set_ylabel("Order Count", fontsize=10)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5)

    axes[1].hist(log_vals, bins=35, color="#319795", edgecolor="white", alpha=0.9)
    axes[1].axvline(
        float(np.mean(log_vals)),
        color="#1A202C",
        linestyle="--",
        linewidth=1.8,
        label=f"Mean = {np.mean(log_vals):.2f}",
    )
    axes[1].axvline(
        float(np.median(log_vals)),
        color="#2B6CB0",
        linestyle=":",
        linewidth=2.0,
        label=f"Median = {np.median(log_vals):.2f}",
    )
    axes[1].set_title(f"Log-Transformed log1p(Order Value) (skew = {log_skew:.4f})", fontsize=11)
    axes[1].set_xlabel("log1p(Order Value in INR)", fontsize=10)
    axes[1].set_ylabel("Order Count", fontsize=10)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.5)

    fig.suptitle(
        f"Order Value Skewness Reduction via log1p (n={len(raw_vals):,}, skew {raw_skew:.4f} -> {log_skew:.4f})",
        fontsize=12.5,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_numeric_correlation_heatmap(df: pd.DataFrame, out_path: Path) -> None:
    """Plot Pearson correlation heatmap over leak-free EDA numeric columns and target."""
    numeric_df = df.select_dtypes(include=np.number)
    selected_cols = [
        col for col in numeric_df.columns if col not in EXCLUDED_NUMERIC_COLUMNS
    ]
    if "delivery_time_min" not in selected_cols:
        selected_cols.append("delivery_time_min")

    corr = numeric_df[selected_cols].corr(method="pearson")

    fig, ax = plt.subplots(figsize=(11.5, 9.2), dpi=DPI)
    im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson Correlation", fontsize=10)

    labels = list(corr.columns)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)

    mat = corr.to_numpy()
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            text_color = "white" if abs(val) > 0.55 else "#1A202C"
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=7.2,
            )

    ax.set_title(
        "Pearson Correlation Heatmap (Non-Leaky Numeric Features & Delivery Time, Train Set)",
        fontsize=12,
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_city_weather_comparison(agg: pd.DataFrame, out_path: Path) -> None:
    """Plot city-wise and weather-wise mean delivery time and cancellation rate."""
    cities = sorted(agg["city"].unique().tolist())
    weather_order = ["clear", "rain", "heavy_rain"]
    weather_labels = {"clear": "Clear", "rain": "Rain", "heavy_rain": "Heavy Rain"}
    weather_colors = {"clear": "#3182CE", "rain": "#D69E2E", "heavy_rain": "#E53E3E"}

    x = np.arange(len(cities))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=DPI)

    for idx, weather in enumerate(weather_order):
        sub = agg[agg["weather"] == weather].set_index("city").reindex(cities)
        offsets = x + (idx - 1) * width
        axes[0].bar(
            offsets,
            sub["mean_delivery_time"].to_numpy(dtype=float),
            width=width,
            color=weather_colors[weather],
            label=weather_labels[weather],
        )
        axes[1].bar(
            offsets,
            sub["cancellation_rate"].to_numpy(dtype=float) * 100.0,
            width=width,
            color=weather_colors[weather],
            label=weather_labels[weather],
        )

    axes[0].set_title("Mean Delivery Time by City & Weather", fontsize=11.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cities, fontsize=9.5)
    axes[0].set_ylabel("Mean Delivery Time (minutes)", fontsize=10)
    axes[0].set_ylim(0, 76)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    axes[1].set_title("Cancellation Rate by City & Weather", fontsize=11.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(cities, fontsize=9.5)
    axes[1].set_ylabel("Cancellation Rate (%)", fontsize=10)
    axes[1].set_ylim(0, 19)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=3,
        frameon=True,
        fontsize=9.5,
        title="Weather Condition",
        title_fontsize=9.5,
    )
    fig.suptitle(
        "City and Weather Performance Breakdown (Imputed Training Partition, n=9,568)",
        fontsize=12.5,
        y=1.04,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df, agg = load_validated_inputs()

    outputs = [
        FIG_DIR / "delivery_time_distribution.png",
        FIG_DIR / "order_value_distribution_log.png",
        FIG_DIR / "numeric_correlation_heatmap.png",
        FIG_DIR / "city_weather_delivery_and_cancellation.png",
    ]

    plot_delivery_time_distribution(df, outputs[0])
    plot_order_value_log_comparison(df, outputs[1])
    plot_numeric_correlation_heatmap(df, outputs[2])
    plot_city_weather_comparison(agg, outputs[3])

    for path in outputs:
        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(f"Failed to write non-empty figure: {path}")
        print(f"Generated: {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
