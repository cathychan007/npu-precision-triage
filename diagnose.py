"""Backward-compatible entry point for the packaged implementation."""
from pathlib import Path
import sys

_SOURCE = str(Path(__file__).resolve().parent / "src")
if _SOURCE not in sys.path:
    sys.path.insert(0, _SOURCE)

from npu_precision_triage.pytest_integration.diagnose import *  # noqa: F401,F403
from npu_precision_triage.pytest_integration.diagnose import main

if __name__ == "__main__":
    raise SystemExit(main())
