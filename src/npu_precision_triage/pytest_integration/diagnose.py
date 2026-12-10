"""Diagnose one pytest precision failure and save a replayable report."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from ..core.compare import compare
from ..core.models import Check, Tensor, TriageError, load_checks, read_json, write_json
from ..compiler.ir_capture import capture_bishengir_pass_ir

TOOL_ROOT = Path(__file__).resolve().parents[3]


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


def run_logged(command, cwd, log_path, timeout, env=None):
    try:
        with log_path.open("wb") as log:
            return subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=timeout).returncode
    except subprocess.TimeoutExpired as exc:
        raise TriageError(f"Timed out, see {log_path}") from exc


def collect_ir_artifacts(output):
    extensions = {".ttir", ".ttgir", ".ttadapter", ".mlir", ".llir", ".ll", ".npubin", ".s"}
    roots = (output / "pytest-ir", output / "pytest-triton-cache")
    return sorted(
        str(path.relative_to(output))
        for root in roots if root.exists()
        for path in root.rglob("*") if path.is_file() and path.suffix in extensions
    )


def compiler_diagnostics(log_path):
    if not log_path.is_file():
        return []
    text = log_path.read_text(encoding="utf-8", errors="replace")
    markers = (
        re.compile(r"\bMLIRCompilationError\b", re.IGNORECASE),
        re.compile(r"\b(?:Triton)?Compile(?:r)?Error\b", re.IGNORECASE),
        re.compile(r"Failed to run [^\n]*pipeline", re.IGNORECASE),
        re.compile(r"read before first write", re.IGNORECASE),
    )
    if not any(pattern.search(text) for pattern in markers):
        return []
    line_markers = ("MLIRCompilationError", "CompileError", "CompilationError", "pipeline",
                    "read before first write", "encounters error:")
    found = []
    for line in text.splitlines():
        if any(marker.lower() in line.lower() for marker in line_markers):
            line = line.strip()
            if line and line not in found:
                found.append(line[-1200:])
    return found[:24] or ["Compiler failure marker found; inspect pytest.log for details."]


def compiler_commands(log_path):
    """Extract backend compiler invocations printed by Triton's debug logger."""
    if not log_path.is_file():
        return []
    pattern = re.compile(r"^\s*\[DEBUG\]\s*cmd(?:_list|\s+list)?\s*:\s*(.+)$", re.IGNORECASE)
    commands = []
    seen = set()
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.search(line)
        if not match:
            continue
        command = match.group(1).strip()
        if not command or command in seen:
            continue
        seen.add(command)
        executable = command.split(maxsplit=1)[0].strip("'\"")
        commands.append({"tool": Path(executable).name, "command": command})
    return commands


def compiler_analysis(log_path):
    """Summarize known compiler failure fingerprints without over-attributing cause."""
    if not log_path.is_file():
        return None
    text = log_path.read_text(encoding="utf-8", errors="replace")
    if not re.search(r"read before first write", text, re.IGNORECASE):
        return None

    pass_name = None
    match = re.search(r"IR Dump After PlanMemory Failed \(([^)]+)\)", text, re.IGNORECASE)
    if match:
        pass_name = match.group(1)
    diagnostic = next(
        (line.strip()[-1200:] for line in text.splitlines()
         if "memref.alloc" in line and "read before first write" in line),
        "memref.alloc read before first write",
    )
    return {
        "category": "read_before_first_write",
        "failing_pass": pass_name,
        "diagnostic": diagnostic,
        "interpretation": (
            "The reported pass found an allocation consumed before a visible write. "
            "This identifies the failure point; inspect the saved MLIR for the alloc, "
            "its writers, and first consumer before attributing the defect to this pass "
            "or an earlier lowering pass."
        ),
    }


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
    pytest_env = None
    if args.dump_ir:
        pytest_cache = out / "pytest-triton-cache"
        pytest_dump = out / "pytest-ir"
        pytest_cache.mkdir()
        pytest_dump.mkdir()
        pytest_env = os.environ.copy()
        pytest_env.update({
            "TRITON_DEBUG": "1",
            "TRITON_KERNEL_DUMP": "1",
            "TRITON_DUMP_DIR": str(pytest_dump),
            "TRITON_CACHE_DIR": str(pytest_cache),
        })
        report["pytest_ir_requested"] = True
        report["pytest_ir_artifacts"] = []
    exit_code = run_logged(command, repo, out / "pytest.log", args.timeout, env=pytest_env)
    report["pytest_exit_code"] = exit_code
    if args.dump_ir:
        report["pytest_ir_artifacts"] = collect_ir_artifacts(out)
    log_path = out / "pytest.log"
    commands = compiler_commands(log_path)
    if commands:
        report["compiler_commands"] = commands
    if args.dump_ir:
        report["bishengir_pass_ir"] = capture_bishengir_pass_ir(
            commands, out, repo, args.timeout)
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
        log_path = out / "pytest.log"
        diagnostics = compiler_diagnostics(log_path)
        if diagnostics:
            report["status"] = "compile_failure"
            report["compiler_diagnostics"] = diagnostics
            analysis = compiler_analysis(log_path)
            if analysis:
                report["compiler_analysis"] = analysis
        else:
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
