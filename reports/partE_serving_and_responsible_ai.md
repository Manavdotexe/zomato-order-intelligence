# Part E — Serving, MLOps & Responsible AI Consolidated Report

## 1. Overview & Implementation Inventory

Part E operationalises the Zomato Order Intelligence platform across REST API serving, release gating, operational monitoring, statistical drift analysis, city-level fairness auditing, privacy inventory, model cards, architectural decision records, and human oversight.

| Area | Canonical Implementation / Wrapper | Detailed Report / Governance Docs | Verification Status |
|---|---|---|---|
| **FastAPI Serving & Parity** | [app/main.py](file:///d:/masai/zomato-order-intelligence/app/main.py), [tests/api_checks.py](file:///d:/masai/zomato-order-intelligence/tests/api_checks.py) | [tests/test_api.py](file:///d:/masai/zomato-order-intelligence/tests/test_api.py) | **Verified** (`17` API tests + 5-row parity `0.000e+00`) |
| **Release Gates** | [mlops/pipeline_gates.py](file:///d:/masai/zomato-order-intelligence/mlops/pipeline_gates.py) → [scripts/release_gates.py](file:///d:/masai/zomato-order-intelligence/scripts/release_gates.py) | [reports/partE_release_gates.md](file:///d:/masai/zomato-order-intelligence/reports/partE_release_gates.md) | **Verified** (normal `exit 0`; `--simulate-failure` `exit 1`) |
| **Monitoring & JSONL Logs** | [mlops/monitoring.py](file:///d:/masai/zomato-order-intelligence/mlops/monitoring.py), [mlops/monitor_predictions.py](file:///d:/masai/zomato-order-intelligence/mlops/monitor_predictions.py) | [reports/partE_monitoring_verification.md](file:///d:/masai/zomato-order-intelligence/reports/partE_monitoring_verification.md) | **Verified** (`200/200` test, 6-field schema summary) |
| **Drift Detection** | [mlops/drift.py](file:///d:/masai/zomato-order-intelligence/mlops/drift.py) → [mlops/detect_data_drift.py](file:///d:/masai/zomato-order-intelligence/mlops/detect_data_drift.py) | [reports/partE_drift_report.md](file:///d:/masai/zomato-order-intelligence/reports/partE_drift_report.md), [reports/partE_drift_results.csv](file:///d:/masai/zomato-order-intelligence/reports/partE_drift_results.csv) | **Verified** (`KS` + `PSI`, 6 numeric + `weather` + shifted experiment) |
| **City Fairness & CIs** | [mlops/fairness_by_city.py](file:///d:/masai/zomato-order-intelligence/mlops/fairness_by_city.py), [mlops/fairness_confidence_intervals.py](file:///d:/masai/zomato-order-intelligence/mlops/fairness_confidence_intervals.py) | [docs/fairness_audit.md](file:///d:/masai/zomato-order-intelligence/docs/fairness_audit.md), [reports/partE_fairness_audit.md](file:///d:/masai/zomato-order-intelligence/reports/partE_fairness_audit.md) | **Verified** (`5` cities, `0.58` threshold, 2,000 bootstrap CIs) |
| **Privacy, Cards, Decisions & Oversight** | `logs/predictions.jsonl`, `models/*` | [docs/privacy_inventory.md](file:///d:/masai/zomato-order-intelligence/docs/privacy_inventory.md), [docs/model_card_eta.md](file:///d:/masai/zomato-order-intelligence/docs/model_card_eta.md), [docs/model_card_cancel_risk.md](file:///d:/masai/zomato-order-intelligence/docs/model_card_cancel_risk.md), [reports/partE_mlp_challenger_card.md](file:///d:/masai/zomato-order-intelligence/reports/partE_mlp_challenger_card.md), [docs/decisions.md](file:///d:/masai/zomato-order-intelligence/docs/decisions.md), [docs/risk_register_and_oversight.md](file:///d:/masai/zomato-order-intelligence/docs/risk_register_and_oversight.md) | **Verified & Reconciled** |
| **Docker Packaging** | [Dockerfile](file:///d:/masai/zomato-order-intelligence/Dockerfile), [.dockerignore](file:///d:/masai/zomato-order-intelligence/.dockerignore), [requirements.txt](file:///d:/masai/zomato-order-intelligence/requirements.txt) | [docs/verification_log.md](file:///d:/masai/zomato-order-intelligence/docs/verification_log.md) | **Verified** (`15 Dec 2026`: image `4080bfc32cb7`, container `ed76bca60a0c` `healthy`, `10/10` endpoints `200`) |

---

## 2. FastAPI Serving, Training-Serving Parity & Endpoint Contract

The canonical serving entrypoint is [app/main.py](file:///d:/masai/zomato-order-intelligence/app/main.py). Saved pipelines (`models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`, `models/cancel_threshold.json`) load once at module startup (`CANCEL_THRESHOLD = 0.58`); support retrieval resources (`all-MiniLM-L6-v2`, Chroma `help_center`, `BM25Okapi`, and `cross-encoder/ms-marco-MiniLM-L-6-v2`) load once lazily in `get_support_resources()`.

- **Endpoints served:** `GET /`, `GET /health` (`{"status": "ok"}`), `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, legacy `POST /predict/cancellation`, `POST /support/ask`, `GET /metrics`.
- **Training-serving equivalence:** `build_model_inputs(OrderRequest)` maps the 9 request fields into exact training schemas with unprovided post-order columns supplied as `np.nan`; each saved sklearn pipeline executes its embedded `FunctionTransformer(build_features)` and `ColumnTransformer`. Unrounded prediction floats are returned. Across 5 non-null test orders (`100376, 105045, 105272, 104708, 101619`), [tests/api_checks.py](file:///d:/masai/zomato-order-intelligence/tests/api_checks.py) and `test_api_offline_parity_five_clean_rows` verified **`0.000e+00` maximum absolute difference** (`rtol=0, atol=1e-9`) for both ETA and cancellation probability, plus identical `flag` classifications at `0.58`.
- **Validation & guardrails:** Invalid payloads (`items=0`, `weather="storm"`, empty/whitespace `/support/ask` question) return HTTP `422`. Prompt-injection queries and harmful requests are refused cleanly without unsupported sources.

---

## 3. Release Gates (`mlops/pipeline_gates.py` / `scripts/release_gates.py`)

Both [scripts/release_gates.py](file:///d:/masai/zomato-order-intelligence/scripts/release_gates.py) and its thin wrapper [mlops/pipeline_gates.py](file:///d:/masai/zomato-order-intelligence/mlops/pipeline_gates.py) execute three release-blocking stages:
- **Data quality:** binary `cancelled` `{0, 1}`, minority share `6.5426% >= 5%`, transformed feature counts (`ETA=29`, `CANCELLATION=34`), `0` missing values, finite values, `0` constant features.
- **Model quality:** ETA RMSE `6.1114` vs. baseline `14.7496` (**`58.57%`** reduction, `>=30%`); Cancellation PR-AUC **`0.2178`** (`>= 2 × 0.0656 = 0.1313`); finite probabilities.
- **Output quality:** Binary `{0, 1}` cancellation predictions; strictly positive ETA predictions (`min = 23.4952 min`).
- **Deliberate failure demonstration:** Running `--simulate-failure` injects one in-memory `0.0` ETA prediction, failing `OUTPUT QUALITY` and returning exit code `1` without touching saved artifacts. Detailed log: [reports/partE_release_gates.md](file:///d:/masai/zomato-order-intelligence/reports/partE_release_gates.md).

---

## 4. Operational Monitoring & Privacy-Safe Logging

- **In-process API monitoring ([mlops/monitoring.py](file:///d:/masai/zomato-order-intelligence/mlops/monitoring.py)):** HTTP middleware measures latency and tracks thread-safe `TOTAL_PREDICTIONS`, `TOTAL_ERRORS`, a 100-request rolling `CANCELLATION_FLAG_RATE` gauge, and a 10,000-observation `PREDICTION_LATENCY` histogram (`P50`, `P95`, `P99`) exposed via `GET /metrics`.
- **200-request verification ([scripts/partE_monitoring_test.py](file:///d:/masai/zomato-order-intelligence/scripts/partE_monitoring_test.py), [reports/partE_monitoring_verification.md](file:///d:/masai/zomato-order-intelligence/reports/partE_monitoring_verification.md)):** Sequentially issued `200` TestClient requests (`100` ETA + `100` cancellation-risk): `200/200` HTTP 200, `0` errors, `200` JSONL records, end-to-end latency `P50=42.316 ms`, `P95=61.132 ms`, `P99=106.422 ms` (middleware `P50=36.769 ms`, `P95=54.782 ms`, `P99=100.468 ms`). Metrics are in-memory per process.
- **Privacy-safe JSONL schema & log summary (`logs/predictions.jsonl`, [mlops/monitor_predictions.py](file:///d:/masai/zomato-order-intelligence/mlops/monitor_predictions.py)):** Prediction logs record strictly 6 operational fields (`timestamp_utc`, `model_version`, `endpoint`, `prediction`, `confidence`, `latency_ms`), excluding raw request payloads and customer/order/restaurant identifiers. `mlops/monitor_predictions.py` summarizes ETA, cancellation probability/flag rates against `models/cancel_threshold.json` (`0.58`), endpoint counts, and `P50/P95/P99` latency directly from this 6-field schema while safely counting any malformed lines.

---

## 5. Offline Drift Analysis (`mlops/drift.py` / `mlops/detect_data_drift.py`)

Both [mlops/detect_data_drift.py](file:///d:/masai/zomato-order-intelligence/mlops/detect_data_drift.py) and its thin wrapper [mlops/drift.py](file:///d:/masai/zomato-order-intelligence/mlops/drift.py) compare `data/train.csv` (`9,568`) against `data/test.csv` (`2,392`) offline across all six numeric features (`items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `promo_used`) via two-sided KS tests and reference-decile PSI (with duplicate quantile edges collapsed) plus categorical PSI on `weather`:
- **Baseline (`train` vs. `test`):** All features `STABLE` (`PSI <= 0.0031`, `KS p >= 0.8324`); actual bin/category counts `[6, 10, 10, 10, 5, 1, 5]`.
- **Shifted experiment (`+4.0 km` distance, `25.00%` `heavy_rain`, `seed=42`):** Detected `SIGNIFICANT_DRIFT` cleanly on `distance_km` (`KS=0.6178`, `PSI=7.6577`, `10` bins) and `weather` (`PSI=0.2328`, `5` categories) while remaining features stayed `STABLE`. Detailed outputs: [reports/partE_drift_report.md](file:///d:/masai/zomato-order-intelligence/reports/partE_drift_report.md) and [reports/partE_drift_results.csv](file:///d:/masai/zomato-order-intelligence/reports/partE_drift_results.csv).
- **Important scope note:** Because privacy-safe API logs omit raw input features, drift checks evaluate offline train/test/shifted datasets rather than live traffic.

---

## 6. City Fairness Audit, Privacy Inventory, Model Cards & Governance

- **Five-city fairness audit ([mlops/fairness_by_city.py](file:///d:/masai/zomato-order-intelligence/mlops/fairness_by_city.py), [mlops/fairness_confidence_intervals.py](file:///d:/masai/zomato-order-intelligence/mlops/fairness_confidence_intervals.py), [docs/fairness_audit.md](file:///d:/masai/zomato-order-intelligence/docs/fairness_audit.md)):**
  - Audited `2,392` test orders across Bengaluru (`518`), Delhi (`450`), Hyderabad (`426`), Mumbai (`525`), and Pune (`473`) at global threshold `0.58` with 2,000-resample percentile 95% CIs.
  - ETA MAE ranged from `4.2584 min` (Hyderabad) to `5.0741 min` (Pune).
  - Cancellation aggregates: **DPD = `0.0603`**, **EOD = `0.1964`** (Bengaluru recall `0.3636` vs. Delhi `0.5600`), **Selection Ratio = `0.6955` (`FLAGGED < 0.80`)** (Mumbai selection rate `0.1981`, FPR `0.1794`). Geographic group differences only; no protected demographic attributes exist.
- **Privacy inventory ([docs/privacy_inventory.md](file:///d:/masai/zomato-order-intelligence/docs/privacy_inventory.md)):** Classifies every field in all six CSV files (`orders.csv`, `customers.csv`, `restaurants.csv`, `interactions.csv`, `tickets.csv`, `anomaly_truth.csv`) and two JSON files (`help_center.json`, `golden_set.json`), distinguishing direct identifiers, linkable business entity identifiers (`restaurant_id`), quasi-identifiers, and non-identifying fields, and documents pseudonymisation vs. anonymisation and identifier-free log minimisation.
- **Model cards & decision records:**
  - ETA Lasso card: [docs/model_card_eta.md](file:///d:/masai/zomato-order-intelligence/docs/model_card_eta.md) / [reports/partE_eta_model_card.md](file:///d:/masai/zomato-order-intelligence/reports/partE_eta_model_card.md) (`RMSE 6.1114`, `MAE 4.6534`, `R² 0.8283`).
  - Cancellation XGBoost card: [docs/model_card_cancel_risk.md](file:///d:/masai/zomato-order-intelligence/docs/model_card_cancel_risk.md) / [reports/partE_cancellation_model_card.md](file:///d:/masai/zomato-order-intelligence/reports/partE_cancellation_model_card.md) (`threshold 0.58`, `PR-AUC 0.2178`, `P 0.1905`, `R 0.4586`, `F1 0.2692`, cost `₹6,183.11/1,000`).
  - Neural challenger card: [reports/partE_mlp_challenger_card.md](file:///d:/masai/zomato-order-intelligence/reports/partE_mlp_challenger_card.md) (`PR-AUC 0.2097`, cost `₹6,339.88/1,000`, kept non-default).
  - Three formal decision records: [docs/decisions.md](file:///d:/masai/zomato-order-intelligence/docs/decisions.md) / [reports/partE_model_decision_records.md](file:///d:/masai/zomato-order-intelligence/reports/partE_model_decision_records.md).
- **Risk register & 3-band human oversight ([docs/risk_register_and_oversight.md](file:///d:/masai/zomato-order-intelligence/docs/risk_register_and_oversight.md), [reports/partE_risk_register_and_oversight.md](file:///d:/masai/zomato-order-intelligence/reports/partE_risk_register_and_oversight.md)):**
  - Covers `R01–R10` and three canonical OOF-calibrated cancellation bands (`Low <0.30`: normal processing, `5,787` OOF orders; `Medium 0.30 to <0.58`: proactive confirmation message, `2,458` OOF orders; `High >=0.58`: escalate to human support call and review, `1,323` OOF orders; total OOF cost `INR 59,325` / `INR 6,200.36 per 1,000`). Prohibits automatic order cancellation, refund denial, or account/rider penalties without human review.

---

## 7. Containerisation Status & Remaining Limitations

- **Verified static Docker configuration:** [Dockerfile](file:///d:/masai/zomato-order-intelligence/Dockerfile), [.dockerignore](file:///d:/masai/zomato-order-intelligence/.dockerignore), [.gitignore](file:///d:/masai/zomato-order-intelligence/.gitignore), and pinned CPU [requirements.txt](file:///d:/masai/zomato-order-intelligence/requirements.txt) (visualisation dependencies kept separate in [requirements-visualization.txt](file:///d:/masai/zomato-order-intelligence/requirements-visualization.txt)). [Dockerfile](file:///d:/masai/zomato-order-intelligence/Dockerfile) includes a zero-dependency Python stdlib `HEALTHCHECK` against `http://127.0.0.1:8000/health` (`--interval=30s --timeout=5s --start-period=20s --retries=3`) and intentionally excludes offline/experimental `prompts/` because production `/support/ask` serves deterministic retrieval-grounded policy text.
- **Verified Docker build, health, and live runtime (15 December 2026):**
  - **Build verification:** `docker build -t zomato-order-intelligence:1.0.0 .` completed cleanly (`Image ID: 4080bfc32cb7`).
  - **Container health verification:** Container `ed76bca60a0c` (`zomato-order-intelligence-api`) reached Docker `HEALTHCHECK` status `healthy`.
  - **Live endpoint verification:** All 10 checked HTTP routes (`GET /`, `/health`, `/info`, `/docs`, `/redoc`, `/openapi.json`, `/metrics`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`) returned `HTTP 200`; `GET /info` and `POST /predict/cancel-risk` verified the canonical `0.58` threshold; `POST /support/ask` initialised its Hugging Face embedding (`sentence-transformers/all-MiniLM-L6-v2`) and cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) models and returned a grounded policy answer (`ZPOL-DL-01`) with one source; and `GET /metrics` returned live counters and latency statistics (`total_predictions: 2`, `total_errors: 0`). Container `/support/ask` requires outbound internet access or a pre-populated/mounted Hugging Face cache on first run because model weights are not baked into the image.
- **Other limitations:** All metrics reflect synthetic data; in-memory `/metrics` counters reset per worker restart; `0.58` threshold uses assumed `₹120 / ₹15` costs; geographic fairness gaps (`selection ratio 0.6955 < 0.80`) require investigation before any real deployment.
