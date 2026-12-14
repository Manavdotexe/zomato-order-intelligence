"""Thin compatibility wrapper delegating drift analysis to mlops/detect_data_drift.py."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mlops.detect_data_drift as _detect_data_drift


def run_drift_detection() -> None:
    """Delegate KS and PSI drift detection without duplicating logic."""
    _detect_data_drift.run_drift_detection()


def main(argv: list[str] | None = None) -> int:
    """CLI entry point preserving mlops/detect_data_drift.py execution."""
    parser = argparse.ArgumentParser(
        description="Zomato Order Intelligence KS and PSI drift detection"
    )
    parser.parse_args(argv)
    run_drift_detection()
    return 0


if __name__ == "__main__":
    sys.exit(main())
