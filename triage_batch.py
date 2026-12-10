"""Run triage on every pytest node collected from one Python test file."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def collect_nodes(repo, test_file, timeout):
    command = [sys.executable, "-m", "pytest", "--collect-only", "-q", test_file]
    try:
        completed = subprocess.run(
            command,
            cwd=repo,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"pytest collection timed out after {timeout:g}s") from exc
    return completed, [
        line.strip().replace(chr(92), "/")
        for line in completed.stdout.splitlines()
        if line.strip().replace(chr(92), "/").startswith(test_file + "::")
    ]


def node_directory(index, node_id):
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", node_id).strip("._-")[:72] or "node"
    digest = hashlib.sha256(node_id.encode("utf-8")).hexdigest()[:10]
    return f"{index:04d}-{slug}-{digest}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--test-file", required=True, help="Python test file relative to --repo")
    parser.add_argument("--output", required=True, type=Path, help="A new batch output directory")
    parser.add_argument("--device", default=os.environ.get("TRIAGE_DEVICE", "npu"))
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--collect-timeout", type=float, default=120.0)
    parser.add_argument("--max-cases", type=int, default=0, help="Limit collected nodes; 0 runs all")
    parser.add_argument("--dump-ir", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args(argv)

    repo = args.repo.resolve()
    if not repo.is_dir():
        parser.error(f"Repository directory does not exist: {repo}")
    test_path = (repo / args.test_file).resolve()
    if not test_path.is_file() or not test_path.is_relative_to(repo) or test_path.suffix != ".py":
        parser.error("--test-file must name a Python file inside --repo")
    relative_test = test_path.relative_to(repo).as_posix()
    if args.repeat < 2 or args.timeout <= 0 or args.collect_timeout <= 0 or args.max_cases < 0:
        parser.error("repeat must be >= 2, timeouts positive, and max-cases nonnegative")

    output = args.output.resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        parser.error(str(exc))

    try:
        collection, nodes = collect_nodes(repo, relative_test, args.collect_timeout)
    except RuntimeError as exc:
        summary = {
            "status": "collection_timeout",
            "repo": str(repo),
            "test_file": relative_test,
            "error": str(exc),
            "nodes_collected": 0,
            "results": [],
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + chr(10), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False))
        return 2
    (output / "collection.log").write_text(collection.stdout, encoding="utf-8")
    if collection.returncode != 0:
        summary = {
            "status": "collection_failed",
            "repo": str(repo),
            "test_file": relative_test,
            "collection_exit_code": collection.returncode,
            "nodes_collected": 0,
            "results": [],
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + chr(10), encoding="utf-8")
        print(json.dumps(summary, allow_nan=False))
        return 2
    if args.max_cases:
        nodes = nodes[:args.max_cases]
    if not nodes:
        summary = {
            "status": "no_tests_collected",
            "repo": str(repo),
            "test_file": relative_test,
            "collection_exit_code": collection.returncode,
            "nodes_collected": 0,
            "results": [],
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + chr(10), encoding="utf-8")
        print(json.dumps(summary, allow_nan=False))
        return 2

    tool_root = Path(__file__).resolve().parent
    results = []
    for index, node_id in enumerate(nodes, start=1):
        case_output = output / node_directory(index, node_id)
        log_path = output / f"{index:04d}.driver.log"
        command = [
            sys.executable,
            str(tool_root / "diagnose.py"),
            "--repo", str(repo),
            "--node-id", node_id,
            "--output", str(case_output),
            "--device", args.device,
            "--repeat", str(args.repeat),
            "--timeout", str(args.timeout),
        ]
        if args.dump_ir:
            command.append("--dump-ir")
        try:
            with log_path.open("w", encoding="utf-8") as log:
                completed = subprocess.run(
                    command,
                    cwd=repo,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            report_path = case_output / "result.json"
            report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
            status = report.get("status", "driver_error")
            result = {
                "nodeid": node_id,
                "status": status,
                "exit_code": completed.returncode,
                "result": str(report_path.relative_to(output)) if report_path.is_file() else None,
                "log": str(log_path.relative_to(output)),
            }
        except OSError as exc:
            result = {
                "nodeid": node_id,
                "status": "driver_error",
                "error": str(exc),
                "log": str(log_path.relative_to(output)),
            }
        results.append(result)
        print(json.dumps(result, ensure_ascii=False))
        if args.fail_fast and result["status"] not in {"pass", "skipped"}:
            break

    passed = sum(item["status"] in {"pass", "skipped"} for item in results)
    summary = {
        "status": "pass" if passed == len(nodes) else "completed_with_failures",
        "repo": str(repo),
        "test_file": relative_test,
        "device": args.device,
        "collection_exit_code": collection.returncode,
        "nodes_collected": len(nodes),
        "nodes_run": len(results),
        "nodes_not_run": len(nodes) - len(results),
        "passed_or_skipped": passed,
        "failed_or_incomplete": len(nodes) - passed,
        "collection_log": "collection.log",
        "results": results,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + chr(10), encoding="utf-8")
    print(json.dumps({"summary": str(output / "summary.json"), **summary}, ensure_ascii=False))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
