
import math

from fastapi.testclient import TestClient

from app.main import (
    app,
    OrderRequest,
    build_model_inputs,
    eta_model,
    cancel_model,
    CANCEL_THRESHOLD,
)

client = TestClient(app)

SAMPLE_ORDER = {
    "restaurant_id": 185,
    "order_ts": "2026-02-11T13:47:00",
    "city": "Pune",
    "items": 4,
    "order_value_inr": 805,
    "distance_km": 6.95,
    "weather": "clear",
    "payment_mode": "upi",
    "promo_used": 0,
}

TOLERANCE = 1e-6


def check_close(name, api_value, offline_value):
    api_value = float(api_value)
    offline_value = float(offline_value)

    difference = abs(api_value - offline_value)

    passed = math.isclose(
        api_value,
        offline_value,
        rel_tol=0,
        abs_tol=TOLERANCE,
    )

    status = "PASS" if passed else "FAIL"

    print(f"\n{name}: {status}")
    print(f"  API prediction:      {api_value}")
    print(f"  Offline prediction:  {offline_value}")
    print(f"  Absolute difference: {difference:.10f}")

    if not passed:
        raise AssertionError(
            f"{name} mismatch: "
            f"API={api_value}, offline={offline_value}"
        )


def main():
    print("=" * 60)
    print("API VS OFFLINE MODEL EQUIVALENCE CHECK")
    print("=" * 60)

    # 1. Prepare identical model inputs.
    order = OrderRequest(**SAMPLE_ORDER)

    eta_input, cancellation_input = build_model_inputs(order)

    # 2. Generate direct offline predictions.
    offline_eta = float(
        eta_model.predict(eta_input)[0]
    )

    offline_cancel_probability = float(
        cancel_model.predict_proba(cancellation_input)[0, 1]
    )

    offline_cancel_flag = (
        offline_cancel_probability >= CANCEL_THRESHOLD
    )

    # 3. Generate predictions through the API.
    eta_response = client.post(
        "/predict/eta",
        json=SAMPLE_ORDER,
    )

    assert eta_response.status_code == 200, (
        f"ETA API failed: {eta_response.status_code} "
        f"{eta_response.text}"
    )

    eta_data = eta_response.json()

    cancel_response = client.post(
        "/predict/cancel-risk",
        json=SAMPLE_ORDER,
    )

    assert cancel_response.status_code == 200, (
        f"Cancellation API failed: {cancel_response.status_code} "
        f"{cancel_response.text}"
    )

    cancel_data = cancel_response.json()

    # 4. Compare ETA using the API's one-decimal precision.
    expected_api_eta = round(offline_eta, 1)

    check_close(
        "ETA prediction equivalence",
        eta_data["eta_minutes"],
        expected_api_eta,
    )

    # 5. Compare cancellation probability using API's four-decimal precision.
    expected_api_probability = round(
        offline_cancel_probability,
        4,
    )

    check_close(
        "Cancellation probability equivalence",
        cancel_data["cancel_probability"],
        expected_api_probability,
    )

    # 6. Compare cancellation decisions.
    api_cancel_flag = cancel_data["flag"]

    assert api_cancel_flag == offline_cancel_flag, (
        "Cancellation flag mismatch: "
        f"API={api_cancel_flag}, offline={offline_cancel_flag}"
    )

    print("\nCancellation decision equivalence: PASS")
    print(f"  API flag:      {api_cancel_flag}")
    print(f"  Offline flag:  {offline_cancel_flag}")
    print(f"  Threshold:     {CANCEL_THRESHOLD}")

    print("\n" + "=" * 60)
    print("ALL API/OFFLINE EQUIVALENCE CHECKS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
