import json
import subprocess
import sys
from pathlib import Path

import pytest

import mlops.drift as drift_wrapper
from mlops.monitor_predictions import (
    load_predictions,
    summarize_predictions,
)

ROOT = Path(__file__).resolve().parents[1]
PIPELINE_GATES_SCRIPT = ROOT / "mlops" / "pipeline_gates.py"


def test_pipeline_gates_wrapper_passes_and_simulates_failure():
    ok = subprocess.run(
        [sys.executable, str(PIPELINE_GATES_SCRIPT)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "FINAL RELEASE STATUS: PASS" in ok.stdout

    fail = subprocess.run(
        [sys.executable, str(PIPELINE_GATES_SCRIPT), "--simulate-failure"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail.returncode == 1
    assert "FINAL RELEASE STATUS: FAIL" in fail.stdout
    assert "[FAIL] OUTPUT QUALITY" in fail.stdout


def test_drift_wrapper_delegates_to_detect_data_drift(monkeypatch):
    called = {"count": 0}

    def fake_run():
        called["count"] += 1

    monkeypatch.setattr(
        drift_wrapper._detect_data_drift,
        "run_drift_detection",
        fake_run,
    )
    assert drift_wrapper.main([]) == 0
    assert called["count"] == 1


def test_monitor_predictions_parses_six_field_privacy_safe_schema(tmp_path):
    log_file = tmp_path / "predictions.jsonl"
    lines = [
        json.dumps(
            {
                "timestamp_utc": "2026-12-14T08:00:00+00:00",
                "model_version": "1.0.0",
                "endpoint": "/predict/eta",
                "prediction": 45.5,
                "confidence": None,
                "latency_ms": 20.0,
            }
        ),
        json.dumps(
            {
                "timestamp_utc": "2026-12-14T08:00:01+00:00",
                "model_version": "1.0.0",
                "endpoint": "/predict/cancel-risk",
                "prediction": 0.65,
                "confidence": 0.65,
                "latency_ms": 30.0,
            }
        ),
        json.dumps(
            {
                "timestamp_utc": "2026-12-14T08:00:02+00:00",
                "model_version": "1.0.0",
                "endpoint": "/predict/cancellation",
                "prediction": 0.25,
                "confidence": 0.25,
                "latency_ms": 10.0,
            }
        ),
        "{corrupted json line",
        "[1, 2, 3]",
        json.dumps({"endpoint": "/predict/eta"}),  # missing prediction
        "",
    ]
    log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    records, malformed = load_predictions(log_file)
    assert len(records) == 4
    assert malformed == 2

    summary = summarize_predictions(
        records,
        malformed_lines=malformed,
        cancel_threshold=0.58,
    )
    assert summary["total_valid_records"] == 4
    assert summary["malformed_lines"] == 2
    assert summary["missing_or_invalid_field_records"] == 1
    assert summary["endpoints"]["/predict/eta"] == 2
    assert summary["endpoints"]["/predict/cancel-risk"] == 1
    assert summary["endpoints"]["/predict/cancellation"] == 1
    assert summary["eta"]["count"] == 1
    assert summary["eta"]["mean_min"] == 45.5
    assert summary["cancellation"]["count"] == 2
    assert summary["cancellation"]["flagged_count"] == 1
    assert summary["cancellation"]["flagged_rate"] == 0.5
    assert summary["latency_ms"]["count"] == 3
    assert summary["latency_ms"]["p50_ms"] == 20.0


def test_monitor_predictions_handles_empty_log(tmp_path):
    empty_log = tmp_path / "empty.jsonl"
    empty_log.write_text("\n\n", encoding="utf-8")

    records, malformed = load_predictions(empty_log)
    assert records == []
    assert malformed == 0

    summary = summarize_predictions(
        records,
        malformed_lines=malformed,
        cancel_threshold=0.58,
    )
    assert summary["total_valid_records"] == 0
    assert summary["eta"]["count"] == 0
    assert summary["cancellation"]["count"] == 0
    assert summary["latency_ms"]["count"] == 0


def test_risk_registers_are_consistent():
    canonical = (ROOT / "docs" / "risk_register_and_oversight.md").read_text(
        encoding="utf-8-sig"
    ).strip()
    report_copy = (
        ROOT / "reports" / "partE_risk_register_and_oversight.md"
    ).read_text(encoding="utf-8-sig").strip()
    assert report_copy == canonical
