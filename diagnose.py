"""Diagnose one pytest precision failure and save a replayable report."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from triage import Check, Tensor, TriageError, compare, load_checks, read_json, write_json

TOOL_ROOT = Path(__file__).resolve().parent


def select_node(repo, nodeid):
    filename, separator, test = nodeid.partition("::")
    path = (repo / filename).resolve()
    if not separator or not test or not path.is_relative_to(repo) or not path.is_file():
        raise TriageError("Select one existing pytest file and a full node ID inside the test checkout")
    return f"{path.relative_to(repo).as_posix()}::{test}"


def replay_adapter(repo, explicit, recorded):
    if explicit is not None:
        path = explicit.resolve()
    elif recorded is not None:
        path = (repo / recorded).resolve()
        if Path(recorded).is_absolute() or not path.is_relative_to(repo):
            raise TriageError("Registered adapter must be inside the test checkout")
    else:
        return None
    if not path.is_file() or path.suffix != ".py":
        raise TriageError(f"Expected a Python replay adapter, got {path}")
    return path


def run_logged(command, cwd, log_path, timeout):
    try:
        with log_path.open("wb") as log:
            return subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
    except subprocess.TimeoutExpired as exc:
        raise TriageError(f"Timed out, see {log_path}") from exc


def verify_replay(capture, replay, status):
    recorded = read_json(capture / "observation.json")
    exact = Check("captured_output", equal_nan=True)
    reference = read_json(replay / "reference" / "tensors.json")["tensors"]["output"]
    expected = compare(Tensor.load(recorded["expected"]), Tensor.load(reference), exact)
    if not expected["match"]:
        return "reference_mismatch", {"expected": expected}
    if status == "localized":
        result = read_json(replay / "repeat-01" / "tensors.json")["tensors"]["output"]
        observed = compare(Tensor.load(recorded["actual"]), Tensor.load(result), exact)
        if not observed["match"]:
            return "replay_changed_output", {"actual": observed}
    return ("not_reproduced" if status == "pass" else status), {"expected": expected}


def diagnose(args, repo, nodeid, out, report):
    capture = out / "capture"
    command = [
        sys.executable,
        "-B",
        str(TOOL_ROOT / "pytest_capture.py"),
        "--precision-output",
        str(capture),
        "--precision-device",
        args.device,
        "--tb=short",
        "-q",
        "--",
        nodeid,
    ]
    report["pytest_argv"] = command
    report["pytest_log"] = "pytest.log"
    exit_code = run_logged(command, repo, out / "pytest.log", args.timeout)
    report["pytest_exit_code"] = exit_code
    path = capture / "pytest.json"
    if not path.is_file():
        raise TriageError("pytest produced no test report; see pytest.log")
    pytest_result = read_json(path)
    report["pytest_report"] = "capture/pytest.json"
    status = pytest_result["status"]
    if status in {"passed", "skipped"} and exit_code == 0:
        report["status"] = "pass" if status == "passed" else "skipped"
        return 0
    if status != "precision_failure" or exit_code != 1:
        report["status"] = "pytest_failure"
        return 2

    report["observation"] = "capture/observation.json"
    case = capture / "case.json"
    if not case.is_file():
        report["status"] = "case_required"
        return 1
    report["case"] = "capture/case.json"
    adapter = replay_adapter(repo, args.adapter, pytest_result["adapter"])
    if adapter is None:
        report["status"] = "adapter_required"
        return 1

    replay = out / "replay"
    argv = [
        sys.executable,
        "-B",
        str(TOOL_ROOT / "triage.py"),
        "--case",
        str(case),
        "--adapter",
        str(adapter),
        "--device",
        args.device,
        "--repeat",
        str(args.repeat),
        "--timeout",
        str(args.timeout),
        "--output",
        str(replay),
    ]
    if args.dump_ir:
        argv.append("--dump-ir")
    report["triage_argv"] = argv
    report["triage_log"] = "triage.log"
    checks = load_checks(read_json(case))
    total_timeout = args.timeout * (args.repeat + len(checks) + 2) + 10
    rc = run_logged(argv, repo, out / "triage.log", total_timeout)
    result = read_json(replay / "result.json")
    report["triage_report"] = "replay/result.json"
    if rc not in (0, 1) or result["status"] == "error":
        report.update(status="triage_failure", error=result.get("error", f"triage exited {rc}"))
        return 2

    status, validation = verify_replay(capture, replay, result["status"])
    report.update(status=status, replay_comparison=validation)
    if status == "localized":
        report.update(last_matching=result["last_matching"], first_divergent=result["first_divergent"])
    return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--node-id", required=True)
    parser.add_argument("--output", required=True, type=Path, help="A new output directory")
    parser.add_argument("--adapter", type=Path, help="Trusted replay adapter override")
    parser.add_argument("--device", default="npu")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120, help="Seconds per pytest run or adapter subprocess")
    parser.add_argument("--dump-ir", action="store_true")
    args = parser.parse_args(argv)
    if not 2 <= args.repeat <= 100 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--repeat must be between 2 and 100, and --timeout must be positive and finite")
    repo = args.repo.resolve()
    out = args.output.resolve()
    try:
        nodeid = select_node(repo, args.node_id)
        out.mkdir(parents=True)
    except (OSError, TriageError) as exc:
        parser.error(str(exc))

    report = {"repo": str(repo), "nodeid": nodeid, "device": args.device}
    try:
        rc = diagnose(args, repo, nodeid, out, report)
    except (OSError, TriageError, ValueError, KeyError, TypeError, OverflowError) as exc:
        report.update(status="error", error=str(exc))
        rc = 2
    result = out / "result.json"
    write_json(result, report)
    print(json.dumps({"result": str(result), **report}, allow_nan=False))
    return rc


if __name__ == "__main__":
    sys.exit(main())
