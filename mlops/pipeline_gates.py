"""Thin compatibility wrapper delegating release-gate checks to scripts/release_gates.py."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import scripts.release_gates as _release_gates


def run_release_gates(simulate_failure: bool = False) -> int:
    """Delegate release-gate evaluation without duplicating gate logic."""
    _release_gates.results.clear()
    return _release_gates.run_release_gates(simulate_failure=simulate_failure)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point preserving scripts/release_gates.py flags and exit codes."""
    parser = argparse.ArgumentParser(
        description="Zomato Order Intelligence pipeline release gates"
    )
    parser.add_argument(
        "--simulate-failure",
        action="store_true",
        help="Inject an invalid ETA output to demonstrate a failing gate.",
    )
    args = parser.parse_args(argv)
    return run_release_gates(simulate_failure=args.simulate_failure)


if __name__ == "__main__":
    sys.exit(main())
