
import pandas as pd

from src.features import build_features


def test_build_features_removes_leakage():
    train = pd.read_csv("data/train.csv")
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    features = build_features(train.head(20), freq_counts)

    forbidden = {
        "delivery_time_min",
        "cancelled",
        "refund_issued",
        "prep_time_min",
        "rider_load",
        "order_id",
        "customer_id",
        "order_ts",
    }

    assert forbidden.isdisjoint(features.columns)


def test_build_features_creates_required_features():
    train = pd.read_csv("data/train.csv")
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    features = build_features(train.head(20), freq_counts)

    required = {
        "hour",
        "is_peak_hour",
        "hour_sin",
        "hour_cos",
        "restaurant_order_frequency",
        "distance_rain_interaction",
        "distance_band",
        "cuisine",
        "avg_prep_min",
    }

    assert required.issubset(features.columns)


def test_peak_hour_logic():
    train = pd.read_csv("data/train.csv")
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    sample = train.head(20).copy()
    sample["order_ts"] = [
        "2026-01-01 19:00:00",
        "2026-01-01 20:00:00",
        "2026-01-01 21:00:00",
        "2026-01-01 18:00:00",
        "2026-01-01 22:00:00",
    ] + sample["order_ts"].iloc[5:].tolist()

    features = build_features(sample, freq_counts)

    assert features["is_peak_hour"].iloc[:5].tolist() == [1, 1, 1, 0, 0]


def test_unknown_restaurant_frequency_is_zero():
    train = pd.read_csv("data/train.csv")
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    sample = train.head(1).copy()
    sample["restaurant_id"] = 999999

    features = build_features(sample, freq_counts)

    assert features["restaurant_order_frequency"].iloc[0] == 0
