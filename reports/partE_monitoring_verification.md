
# Part E – Monitoring Verification Report

## 1. Objective

The objective of this verification was to test the API monitoring implementation under multiple prediction requests and confirm that request counts, error counts, cancellation-risk flags, latency measurements, and privacy-safe logging work as expected.

## 2. Monitoring Components

The monitoring implementation includes the following metrics:

| Metric | Description |
|---|---|
| Total predictions | Counts prediction API requests |
| Total errors | Counts requests returning HTTP status codes of 400 or higher |
| Cancellation flag rate | Tracks the fraction of flagged cancellation predictions in the latest 100 observations |
| Prediction latency | Measures API processing latency in milliseconds |
| Latency percentiles | Reports P50, P95, and P99 latency |

### Metric Storage

- Prediction and error counters are thread-safe.
- Cancellation flag observations use a rolling window of 100 predictions.
- Latency observations use a bounded rolling window of up to 10,000 requests.
- Percentiles are calculated using NumPy.
- Metrics are maintained in process memory and reset when the application restarts.

## 3. Test Methodology

The monitoring test was executed using:

```powershell
python -m scripts.partE_monitoring_test
```

The test generated 200 prediction API requests across the ETA and cancellation-risk endpoints.

The verification checked:

1. Successful API responses.
2. Number of generated JSONL log records.
3. Total error count.
4. Cancellation flag rate.
5. End-to-end request latency.
6. Middleware-recorded latency percentiles.

## 4. Test Results

### Request and Logging Results

| Metric | Observed Result |
|---|---:|
| Total requests | 200 |
| Successful requests | 200 |
| Failed requests | 0 |
| JSONL records | 200 |
| Total errors | 0 |
| Cancellation flag rate | 0.0000 |

### End-to-End Latency

| Percentile | Latency |
|---|---:|
| P50 | 42.713 ms |
| P95 | 65.444 ms |
| P99 | 113.159 ms |

### Middleware Latency

| Metric | Observed Result |
|---|---:|
| Observations | 200 |
| P50 | 37.359 ms |
| P95 | 56.460 ms |
| P99 | 101.151 ms |

## 5. Privacy Verification

The monitoring implementation records operational metadata rather than complete prediction request bodies.

The JSONL logs contain:

- UTC timestamp
- Model version
- API endpoint
- Prediction
- Confidence
- Request latency

Customer identifiers and raw request bodies are not intentionally recorded in these monitoring logs.

## 6. Observations

- All 200 test requests completed successfully.
- The number of JSONL records matched the number of requests.
- No HTTP errors were recorded during the test.
- The monitoring middleware successfully collected latency measurements.
- Cancellation flag monitoring returned a rate of 0.0000 for this test run.
- Latency measurements were successfully calculated at P50, P95, and P99.

The cancellation flag rate is specific to the tested predictions and does not establish that the model never predicts cancellation risk.

## 7. Limitations

- Metrics are stored in application memory and are reset when the process restarts.
- Metrics are process-local and are not shared across multiple application workers.
- The bounded latency window retains only the latest 10,000 observations.
- The cancellation flag rate is calculated over the latest 100 observations.
- This verification uses a controlled synthetic test environment and does not represent real-world production traffic.

## 8. Conclusion

The Part E monitoring verification completed successfully.

All 200 prediction requests returned successful responses, 200 JSONL records were generated, and no errors were recorded.

The monitoring implementation successfully measured request latency, calculated latency percentiles, tracked cancellation flags, and maintained operational counters.

**Final Status: PASS**
