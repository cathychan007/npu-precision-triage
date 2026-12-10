"""Backward-compatible pytest plugin and executable entry point."""
from pathlib import Path
import sys

_SOURCE = str(Path(__file__).resolve().parent / "src")
if _SOURCE not in sys.path:
    sys.path.insert(0, _SOURCE)

import npu_precision_triage.pytest_integration.capture as _capture
from npu_precision_triage.pytest_integration.capture import *  # noqa: F401,F403

if __name__ == "__main__":
    sys.path.insert(1, str(Path.cwd()))
    sys.modules.setdefault("pytest_capture", _capture)
    raise SystemExit(_capture.pytest.main(sys.argv[1:], plugins=[_capture]))
