
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import (
    app,
    eta_model,
    cancel_model,
    CANCEL_THRESHOLD,
)

TEST_DATA_PATH = ROOT / "data" / "test.csv"
TOLERANCE = 1e-9

client = TestClient(app)


def build_order_payload(row: pd.Series) -> dict:
    """Extract the nine OrderRequest fields from a clean test row."""
    return {
        "restaurant_id": int(row["restaurant_id"]),
        "order_ts": str(row["order_ts"]),
        "city": str(row["city"]),
        "items": int(row["items"]),
        "order_value_inr": float(row["order_value_inr"]),
        "distance_km": float(row["distance_km"]),
        "weather": str(row["weather"]),
        "payment_mode": str(row["payment_mode"]),
        "promo_used": int(row["promo_used"]),
    }


def check_parity(label: str, order_id: int, api_value: float, offline_value: float):
    """Assert unrounded API/offline parity within rtol=0, atol=1e-9."""
    api_val = float(api_value)
    offline_val = float(offline_value)
    abs_diff = abs(api_val - offline_val)

    assert np.isclose(api_val, offline_val, rtol=0, atol=TOLERANCE), (
        f"{label} mismatch for order_id={order_id}: "
        f"API={api_val!r}, offline={offline_val!r}, abs_diff={abs_diff:.12e}"
    )

    print(
        f"  [{label}] order_id={order_id} | "
        f"offline={offline_val:.12f} | api={api_val:.12f} | "
        f"abs_diff={abs_diff:.3e} | PASS"
    )
    return abs_diff


def main():
    print("=" * 72)
    print("API VS OFFLINE MODEL EQUIVALENCE CHECK (5 CLEAN TEST ROWS)")
    print(f"Tolerance: rtol=0, atol={TOLERANCE:.0e} | No rounding before comparison")
    print("=" * 72)

    test_df = pd.read_csv(TEST_DATA_PATH)
    clean_rows = test_df.dropna().head(5).copy()

    assert len(clean_rows) == 5, (
        f"Expected 5 clean test rows, found {len(clean_rows)}"
    )

    eta_diffs = []
    cancel_diffs = []

    for _, row in clean_rows.iterrows():
        order_id = int(row["order_id"])
        payload = build_order_payload(row)

        # Direct offline predictions from the raw test row (dropping only target).
        raw_eta_df = pd.DataFrame([row.drop(labels=["delivery_time_min"])])
        raw_cancel_df = pd.DataFrame([row.drop(labels=["cancelled"])])

        offline_eta = float(eta_model.predict(raw_eta_df)[0])
        offline_cancel_prob = float(
            cancel_model.predict_proba(raw_cancel_df)[0, 1]
        )
        offline_cancel_flag = bool(offline_cancel_prob >= CANCEL_THRESHOLD)

        # Live API predictions through TestClient.
        eta_response = client.post("/predict/eta", json=payload)
        assert eta_response.status_code == 200, (
            f"ETA API failed for order_id={order_id}: "
            f"{eta_response.status_code} {eta_response.text}"
        )
        eta_data = eta_response.json()

        cancel_response = client.post("/predict/cancel-risk", json=payload)
        assert cancel_response.status_code == 200, (
            f"Cancellation API failed for order_id={order_id}: "
            f"{cancel_response.status_code} {cancel_response.text}"
        )
        cancel_data = cancel_response.json()

        print(f"\nOrder ID: {order_id}")
        eta_diffs.append(
            check_parity("ETA", order_id, eta_data["eta_minutes"], offline_eta)
        )
        cancel_diffs.append(
            check_parity(
                "CANCEL_PROB",
                order_id,
                cancel_data["cancel_probability"],
                offline_cancel_prob,
            )
        )

        api_flag = bool(cancel_data["flag"])
        assert api_flag == offline_cancel_flag, (
            f"Cancellation flag mismatch for order_id={order_id}: "
            f"API={api_flag}, offline={offline_cancel_flag}"
        )
        print(
            f"  [CANCEL_FLAG] order_id={order_id} | "
            f"offline={offline_cancel_flag} | api={api_flag} | "
            f"threshold={CANCEL_THRESHOLD} | PASS"
        )

    print("\n" + "=" * 72)
    print(f"Max ETA abs diff across 5 rows:         {max(eta_diffs):.3e}")
    print(f"Max Cancel Prob abs diff across 5 rows: {max(cancel_diffs):.3e}")
    print("ALL 5-ROW API/OFFLINE EQUIVALENCE CHECKS PASSED")
    print("=" * 72)


if __name__ == "__main__":
    main()
