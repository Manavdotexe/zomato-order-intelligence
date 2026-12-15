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

---

# Part E - Live Docker Build & Runtime Verification (15 December 2026)

- **Build verification:** `docker build -t zomato-order-intelligence:1.0.0 .` succeeded (`Image ID: 4080bfc32cb7`).
- **Container startup & health verification:** Container `ed76bca60a0c` (`zomato-order-intelligence-api`, `0.0.0.0:8000->8000/tcp`) reported Docker `HEALTHCHECK` status `healthy` against `GET /health`.
- **Live HTTP endpoint verification (10/10 returned `HTTP 200`):**
  - `GET /`, `GET /health`, `GET /info`, `GET /docs`, `GET /redoc`, `GET /openapi.json`
  - `POST /predict/eta` (valid `OrderRequest` → `eta_minutes: 61.49960339176765`)
  - `POST /predict/cancel-risk` (verified canonical `threshold: 0.58`, `cancel_probability: 0.33258646726608276`)
  - `POST /support/ask` (initialised Hugging Face `sentence-transformers/all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2` models and returned grounded policy `ZPOL-DL-01` with one supporting source)
  - `GET /metrics` (`total_predictions: 2`, `total_errors: 0`, `cancellation_flag_rate: 0.0`, `latency.count: 2`)
- **Operational requirement:** Because Hugging Face weights are not baked into the image, first-run `/support/ask` inside the container requires internet access or a pre-populated/mounted Hugging Face cache.
