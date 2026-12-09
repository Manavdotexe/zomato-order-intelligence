
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "release_gates.py"


def run_release_gate(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_release_gates_pass():
    result = run_release_gate()

    assert result.returncode == 0, result.stdout + result.stderr
    assert "DATA QUALITY: PASS" in result.stdout
    assert "MODEL QUALITY: PASS" in result.stdout
    assert "OUTPUT QUALITY: PASS" in result.stdout
    assert "FINAL RELEASE STATUS: PASS" in result.stdout


def test_release_gates_detect_deliberate_failure():
    result = run_release_gate("--simulate-failure")

    assert result.returncode == 1
    assert "All ETA predictions are positive" in result.stdout
    assert "[FAIL] OUTPUT QUALITY" in result.stdout
    assert "FINAL RELEASE STATUS: FAIL" in result.stdout
