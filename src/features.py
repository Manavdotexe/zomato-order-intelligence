
from pathlib import Path

import numpy as np
import pandas as pd


RESTAURANT_DATA_PATH = Path("data/restaurants.csv")


def build_features(df, freq_counts):
    """
    Create leak-free ETA prediction features.

    Parameters
    ----------
    df : pandas.DataFrame
        Raw order records.
    freq_counts : dict
        Restaurant order frequencies calculated from training data only.

    Returns
    -------
    pandas.DataFrame
        Feature-engineered data without target or post-order information.
    """
    df = df.copy()

    # 1. Join restaurant metadata.
    restaurants = pd.read_csv(RESTAURANT_DATA_PATH)

    df = df.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one"
    )

    # 2. Extract order hour.
    order_time = pd.to_datetime(df["order_ts"], errors="coerce")

    df["hour"] = order_time.dt.hour
    df["is_peak_hour"] = df["hour"].between(19, 21).astype(int)

    # 3. Cyclical hour encoding.
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # 4. Restaurant frequency encoding.
    df["restaurant_order_frequency"] = (
        df["restaurant_id"].map(freq_counts).fillna(0)
    )

    # 5. Interaction feature: distance × rain indicator.
    rain_indicator = df["weather"].isin(
        ["rain", "heavy_rain"]
    ).astype(int)

    df["distance_rain_interaction"] = (
        df["distance_km"] * rain_indicator
    )

    # 6. Distance bands.
    df["distance_band"] = pd.cut(
        df["distance_km"],
        bins=[-np.inf, 3, 7, np.inf],
        labels=["short", "medium", "long"]
    )

    # 7. Remove identifiers, raw timestamp and leakage columns.
    excluded_columns = [
        "order_id",
        "customer_id",
        "restaurant_id",
        "order_ts",
        "prep_time_min",
        "rider_load",
        "delivery_time_min",
        "cancelled",
        "refund_issued"
    ]

    df = df.drop(columns=excluded_columns, errors="ignore")

    return df
