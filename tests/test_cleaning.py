import pandas as pd

from src.cleaning import (
    remove_duplicates,
    standardise_strings,
    correct_data_types,
    remove_impossible_values,
    clean_orders,
)


def sample_data():
    return pd.DataFrame({
        "order_id": [1, 2, 3, 4],
        "city": [" Bangalore ", "Mumbai", " Delhi ", "Pune"],
        "weather": [" clear ", "rain", "NA", "heavy_rain"],
        "order_value_inr": [
            "INR 1,200", "INR 850", "INR 500", "INR 1,500"
        ],
        "order_ts": [
            "2026-12-01 10:30",
            "02/12/2026 11:45",
            "2026-12-03 12:00",
            "04/12/2026 13:15"
        ],
        "items": [2, 1, 0, 3],
        "distance_km": [3.5, 5.0, 2.0, 0.0],
        "prep_time_min": [15.0, 20.0, None, 25.0],
        "rider_load": [2.0, 3.0, 1.0, None],
    })


def test_remove_duplicates():
    df = pd.DataFrame({
        "order_id": [1, 1, 2],
        "city": ["Pune", "Pune", "Mumbai"]
    })

    result = remove_duplicates(df)

    assert len(result) == 2
    assert result["order_id"].is_unique


def test_standardise_strings():
    result = standardise_strings(sample_data())

    assert result.loc[0, "city"] == "Bengaluru"
    assert result.loc[0, "weather"] == "clear"
    assert pd.isna(result.loc[2, "weather"])


def test_correct_data_types():
    result = correct_data_types(sample_data())

    assert pd.api.types.is_numeric_dtype(result["order_value_inr"])
    assert result.loc[0, "order_value_inr"] == 1200
    assert result.loc[1, "order_value_inr"] == 850

    assert pd.api.types.is_datetime64_any_dtype(result["order_ts"])
    assert result.loc[0, "order_ts"] == pd.Timestamp("2026-12-01 10:30")
    assert result.loc[1, "order_ts"] == pd.Timestamp("2026-12-02 11:45")


def test_remove_impossible_values():
    result = remove_impossible_values(sample_data())

    assert len(result) == 2
    assert (result["items"] >= 1).all()
    assert (result["distance_km"] > 0).all()


def test_clean_orders_pipeline(tmp_path):
    df = sample_data()

    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    audit_file = tmp_path / "partA_data_audit.md"

    result = clean_orders(df, audit_path=audit_file)

    assert len(result) == 2
    assert result["order_id"].is_unique
    assert result.loc[0, "city"] == "Bengaluru"

    assert pd.api.types.is_numeric_dtype(result["order_value_inr"])
    assert pd.api.types.is_datetime64_any_dtype(result["order_ts"])

    assert audit_file.exists()

    report = audit_file.read_text(encoding="utf-8")
    assert "Part A - Data Cleaning Audit" in report
    assert "Impossible values removed" in report
