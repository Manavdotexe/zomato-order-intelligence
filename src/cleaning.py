
from pathlib import Path

import pandas as pd


# Columns used to track missing values in the cleaning audit
AUDIT_COLUMNS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
]


def load_raw_data(path="data/orders.csv"):
    """Load raw data while preserving literal NA values."""
    return pd.read_csv(
        path,
        keep_default_na=False,
        na_values=[""]
    )


def remove_duplicates(df):
    """Remove exact duplicate rows."""
    return df.drop_duplicates().copy()


def standardise_strings(df):
    """Standardise strings, cities and weather values."""
    df = df.copy()

    for column in df.select_dtypes(include=["object", "str"]).columns:
        df[column] = df[column].str.strip()

    df["city"] = df["city"].str.title()

    df["city"] = df["city"].replace({
        "Bangalore": "Bengaluru"
    })

    df["weather"] = df["weather"].replace("NA", pd.NA)

    return df


def correct_data_types(df):
    """Convert currency and timestamps to appropriate types."""
    df = df.copy()

    df["order_value_inr"] = (
        df["order_value_inr"]
        .astype(str)
        .str.replace("INR ", "", regex=False)
        .str.replace(",", "", regex=False)
    )

    df["order_value_inr"] = pd.to_numeric(
        df["order_value_inr"],
        errors="raise"
    )

    date_format_1 = pd.to_datetime(
        df["order_ts"],
        format="%Y-%m-%d %H:%M",
        errors="coerce"
    )

    date_format_2 = pd.to_datetime(
        df["order_ts"],
        format="%d/%m/%Y %H:%M",
        errors="coerce"
    )

    df["order_ts"] = date_format_1.fillna(date_format_2)

    return df


def remove_impossible_values(df):
    """Remove orders with zero items or non-positive distance."""
    df = df.copy()

    df = df[
        (df["items"] >= 1) &
        (
            df["distance_km"].isna() |
            (df["distance_km"] > 0)
        )
    ]

    return df.copy()


def clean_orders(df, audit_path="reports/partA_data_audit.md"):
    """
    Apply the four cleaning steps in sequence and generate
    a Markdown audit report containing row and missing-cell counts.
    """

    audit_log = []

    def record_stage(stage_name, data):
        missing_cells = int(
            data[AUDIT_COLUMNS].isna().sum().sum()
        )

        audit_log.append({
            "Cleaning stage": stage_name,
            "Rows remaining": len(data),
            "Missing cells": missing_cells
        })

    # Initial raw data
    record_stage("Raw data", df)

    # Step 1: Remove duplicates
    df = remove_duplicates(df)
    record_stage("Duplicates removed", df)

    # Step 2: Standardise strings
    df = standardise_strings(df)
    record_stage("Strings standardised", df)

    # Step 3: Correct data types
    df = correct_data_types(df)
    record_stage("Data types corrected", df)

    # Step 4: Remove impossible values
    df = remove_impossible_values(df)
    record_stage("Impossible values removed", df)

    # Generate Markdown report
    report = pd.DataFrame(audit_log)

    report_path = Path(audit_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report_content = (
        "# Part A - Data Cleaning Audit\n\n"
        "Missing-cell counts are calculated across "
        "`distance_km`, `prep_time_min`, `rider_load`, "
        "and `weather`.\n\n"
        + report.to_markdown(index=False)
        + "\n"
    )

    report_path.write_text(
        report_content,
        encoding="utf-8"
    )

    print("\nCleaning audit report generated:", report_path)

    print(report.to_string(index=False))

    return df
