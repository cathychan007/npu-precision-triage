"""Command-line entry point for core precision replay."""

import argparse
import json
import math
import sys
from pathlib import Path

from .models import TriageError, load_checks, read_json, write_json
from .runner import Runner, diagnose


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="A new output directory")
    parser.add_argument("--device", default="npu", help="Device argument forwarded to the adapter")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120.0, help="Seconds allowed per adapter process")
    parser.add_argument("--dump-ir", action="store_true", help="Capture IR in a fresh cache after localization")
    args = parser.parse_args(argv)
    if not 2 <= args.repeat <= 100 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--repeat must be between 2 and 100, and --timeout must be positive and finite")
    out = args.output.resolve()
    try:
        out.mkdir(parents=True)
    except OSError as exc:
        parser.error(str(exc))
    try:
        runner = Runner(args.case.resolve(), args.adapter.resolve(), out, args.device, args.timeout)
        checks = load_checks(read_json(runner.case))
        report = diagnose(runner, checks, args.repeat, args.dump_ir)
    except (TriageError, OSError, ValueError, OverflowError) as exc:
        report = {"status": "error", "error": str(exc)}
    write_json(out / "result.json", report)
    print(json.dumps({"result": str(out / "result.json"), **report}, allow_nan=False))
    return {"pass": 0, "error": 2}.get(report["status"], 1)
