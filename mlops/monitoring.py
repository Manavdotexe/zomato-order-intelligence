
from collections import deque
from threading import Lock

import numpy as np


class Counter:
    """Thread-safe monotonically increasing counter."""

    def __init__(self):
        self.value = 0
        self._lock = Lock()

    def inc(self, amount=1):
        with self._lock:
            self.value += amount

    def get(self):
        with self._lock:
            return self.value


class Gauge:
    """Tracks the fraction of flagged predictions in the latest 100."""

    def __init__(self, window_size=100):
        self.values = deque(maxlen=window_size)
        self._lock = Lock()

    def observe(self, flagged):
        with self._lock:
            self.values.append(bool(flagged))

    def get(self):
        with self._lock:
            if not self.values:
                return 0.0

            return sum(self.values) / len(self.values)

    def count(self):
        with self._lock:
            return len(self.values)


class Histogram:
    """Stores the latest 10,000 latency observations."""

    def __init__(self, window_size=10_000):
        self.values = deque(maxlen=window_size)
        self._lock = Lock()

    def observe(self, value):
        with self._lock:
            self.values.append(float(value))

    def percentiles(self):
        with self._lock:
            if not self.values:
                return {
                    "count": 0,
                    "p50_ms": None,
                    "p95_ms": None,
                    "p99_ms": None,
                }

            values = np.asarray(list(self.values), dtype=float)

        return {
            "count": len(values),
            "p50_ms": round(float(np.percentile(values, 50)), 3),
            "p95_ms": round(float(np.percentile(values, 95)), 3),
            "p99_ms": round(float(np.percentile(values, 99)), 3),
        }


# =========================================================
# REQUIRED OPERATIONAL METRICS
# =========================================================

TOTAL_PREDICTIONS = Counter()
TOTAL_ERRORS = Counter()

CANCELLATION_FLAG_RATE = Gauge(window_size=100)
PREDICTION_LATENCY = Histogram(window_size=10_000)


# =========================================================
# METRIC RECORDING FUNCTIONS
# =========================================================

def record_request(status_code, latency_ms):
    """Record one prediction API request."""

    TOTAL_PREDICTIONS.inc()

    if status_code >= 400:
        TOTAL_ERRORS.inc()

    PREDICTION_LATENCY.observe(latency_ms)


def record_cancellation_flag(flag):
    """Update the rolling cancellation-risk gauge."""

    CANCELLATION_FLAG_RATE.observe(flag)


# =========================================================
# METRICS API
# =========================================================

def get_metrics():
    """Return a snapshot of all monitoring metrics."""

    return {
        "total_predictions": TOTAL_PREDICTIONS.get(),
        "total_errors": TOTAL_ERRORS.get(),
        "cancellation_flag_rate": round(
            CANCELLATION_FLAG_RATE.get(), 4
        ),
        "cancellation_window_size": CANCELLATION_FLAG_RATE.count(),
        "latency": PREDICTION_LATENCY.percentiles(),
    }
