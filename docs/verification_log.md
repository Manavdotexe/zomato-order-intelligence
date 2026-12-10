# Part E - Monitoring and 200-Request Verification

## Test configuration

- Framework: FastAPI TestClient
- ETA requests: 100
- Cancellation-risk requests: 100
- Total simulated requests: 200
- Execution: Sequential

## Request results

- Successful requests: 200/200
- Failed requests: 0
- JSONL records generated: 200

## End-to-end request latency

| Metric | Latency (ms) |
|---|---:|
| P50 | 42.316 |
| P95 | 61.132 |
| P99 | 106.422 |

These percentiles measure the full TestClient request round trip, including application processing.

## API monitoring metrics

- Total prediction requests: 200
- Total errors: 0
- Cancellation flag rate: 0.0000
- Cancellation gauge window: 100

- Middleware latency P50: 36.769 ms
- Middleware latency P95: 54.782 ms
- Middleware latency P99: 100.468 ms

Middleware latency and TestClient round-trip latency are different measurements.

## Privacy verification

- Raw request bodies are not logged.
- Customer and order identifiers are not logged.
- Sensitive request fields are checked against every new record.

## 20 sample JSONL records

```json
{"timestamp_utc": "2026-12-10T08:37:18.263508+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 61.4996, "confidence": null, "latency_ms": 96.038}
{"timestamp_utc": "2026-12-10T08:37:18.320410+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 61.4996, "confidence": null, "latency_ms": 48.434}
{"timestamp_utc": "2026-12-10T08:37:18.364920+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 61.4996, "confidence": null, "latency_ms": 36.603}
{"timestamp_utc": "2026-12-10T08:37:18.406116+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 61.4996, "confidence": null, "latency_ms": 33.791}
{"timestamp_utc": "2026-12-10T08:37:18.454296+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 61.4996, "confidence": null, "latency_ms": 35.781}
{"timestamp_utc": "2026-12-10T08:37:18.493455+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 61.4996, "confidence": null, "latency_ms": 31.531}
{"timestamp_utc": "2026-12-10T08:37:18.517027+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 61.4996, "confidence": null, "latency_ms": 17.615}
{"timestamp_utc": "2026-12-10T08:37:18.558370+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 61.4996, "confidence": null, "latency_ms": 35.673}
{"timestamp_utc": "2026-12-10T08:37:18.604094+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 61.4996, "confidence": null, "latency_ms": 34.501}
{"timestamp_utc": "2026-12-10T08:37:18.649357+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 61.4996, "confidence": null, "latency_ms": 34.356}
{"timestamp_utc": "2026-12-10T08:37:18.700943+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 61.4996, "confidence": null, "latency_ms": 44.868}
{"timestamp_utc": "2026-12-10T08:37:18.745523+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 61.4996, "confidence": null, "latency_ms": 37.381}
{"timestamp_utc": "2026-12-10T08:37:18.792250+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 61.4996, "confidence": null, "latency_ms": 38.019}
{"timestamp_utc": "2026-12-10T08:37:18.840758+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 61.4996, "confidence": null, "latency_ms": 38.317}
{"timestamp_utc": "2026-12-10T08:37:18.884152+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 61.4996, "confidence": null, "latency_ms": 35.148}
{"timestamp_utc": "2026-12-10T08:37:18.929724+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 61.4996, "confidence": null, "latency_ms": 36.012}
{"timestamp_utc": "2026-12-10T08:37:18.990002+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 61.4996, "confidence": null, "latency_ms": 53.074}
{"timestamp_utc": "2026-12-10T08:37:19.032755+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 61.4996, "confidence": null, "latency_ms": 35.077}
{"timestamp_utc": "2026-12-10T08:37:19.082645+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 61.4996, "confidence": null, "latency_ms": 42.056}
{"timestamp_utc": "2026-12-10T08:37:19.125669+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 61.4996, "confidence": null, "latency_ms": 34.116}
```

## Final result

**PASS**
