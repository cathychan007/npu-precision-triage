"""Replay a precision failure and locate its first divergent checkpoint."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

FLOAT_DTYPES = {"float16", "bfloat16", "float32", "float64"}
NONFINITE = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}


class TriageError(Exception):
    """An invalid case, adapter result, or failed experiment."""


def read_json(path):

    def invalid_constant(token):
        raise TriageError(f"{path}: encode nonfinite tensor values as strings, got {token}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=invalid_constant)


def write_json(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def limits(dtype):
    match = re.fullmatch(r"(u?)int(8|16|32|64)", dtype)
    if not match:
        return None
    unsigned, bits = match.groups()
    bits = int(bits)
    return (0, 2**bits - 1) if unsigned else (-(2**(bits - 1)), 2**(bits - 1) - 1)


@dataclass(frozen=True)
class Tensor:
    dtype: str
    shape: tuple
    values: list

    @classmethod
    def load(cls, data):
        if not isinstance(data, dict):
            raise TriageError("Expected a tensor object")
        dtype, shape, values = (data.get(k) for k in ("dtype", "shape", "values"))
        if not isinstance(dtype, str) or not isinstance(shape, list) or not isinstance(values, list):
            raise TriageError("Tensor needs dtype, shape, and flattened values")
        if any(type(dim) is not int or dim < 0 for dim in shape) or math.prod(shape) != len(values):
            raise TriageError("Invalid shape or number of tensor values")

        bounds = limits(dtype)
        if dtype in FLOAT_DTYPES:
            for value in values:
                if type(value) in (int, float):
                    if not math.isfinite(float(value)):
                        raise TriageError(f"Expected a finite {dtype} number or a nonfinite string")
                elif not isinstance(value, str) or value not in NONFINITE:
                    raise TriageError(f"Invalid {dtype} value: {value!r}")
        elif bounds is not None:
            low, high = bounds
            if any(type(value) is not int or not low <= value <= high for value in values):
                raise TriageError(f"Invalid {dtype} integer value")
        elif dtype == "bool":
            if any(type(value) is not bool for value in values):
                raise TriageError("Expected boolean values")
        else:
            raise TriageError(f"Unsupported dtype: {dtype}")
        return cls(dtype, tuple(shape), values)


@dataclass(frozen=True)
class Check:
    name: str
    atol: float = 0.0
    rtol: float = 0.0
    equal_nan: bool = False


def load_checks(data):
    if not isinstance(data, dict) or not isinstance(data.get("checks"), list):
        raise TriageError("Case needs an ordered checks list")
    checks = []
    for item in data["checks"]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"]:
            raise TriageError("Each checkpoint needs a name")
        atol, rtol = item.get("atol", 0.0), item.get("rtol", 0.0)
        if any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in (atol, rtol)):
            raise TriageError("Tolerances must be finite nonnegative numbers")
        equal_nan = item.get("equal_nan", False)
        if type(equal_nan) is not bool:
            raise TriageError("equal_nan must be a boolean")
        checks.append(Check(item["name"], atol, rtol, equal_nan))
    if not checks or checks[-1].name != "output" or len({c.name for c in checks}) != len(checks):
        raise TriageError("Checkpoint names must be unique and end with output")
    return checks


def compare(expected, actual, check):
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        return {
            "match": False,
            "reason": "dtype_or_shape",
            "expected": {"dtype": expected.dtype, "shape": expected.shape},
            "actual": {"dtype": actual.dtype, "shape": actual.shape},
        }
    count, samples, max_abs = 0, [], 0
    floating = expected.dtype in FLOAT_DTYPES
    for i, (want, got) in enumerate(zip(expected.values, actual.values)):
        abs_error = None
        if floating:
            a = NONFINITE[got] if isinstance(got, str) else float(got)
            b = NONFINITE[want] if isinstance(want, str) else float(want)
            if math.isfinite(a) and math.isfinite(b):
                abs_error = abs(a - b)
                max_abs = max(max_abs, abs_error)
                bound = check.atol + check.rtol * abs(b)
                if math.isinf(abs_error) and math.isinf(bound):
                    ok = abs(a / 2 - b / 2) <= check.atol / 2 + check.rtol * (abs(b) / 2)
                else:
                    ok = abs_error <= bound
            else:
                ok = a == b or (check.equal_nan and math.isnan(a) and math.isnan(b))
        else:
            ok = want == got
        if not ok:
            count += 1
            if len(samples) < 8:
                item = {"flat_index": i, "expected": want, "actual": got}
                if abs_error is not None:
                    item["abs_error"] = "inf" if math.isinf(abs_error) else abs_error
                samples.append(item)
    result = {"match": count == 0, "mismatches": count, "elements": len(expected.values), "samples": samples}
    if floating:
        result["max_abs_error"] = "inf" if math.isinf(max_abs) else max_abs
    return result


class Runner:

    def __init__(self, case, adapter, output, device, timeout):
        self.output = output
        self.case = output / "case.json"
        self.adapter = output / "adapter.py"
        snapshots = [(case, self.case), (adapter, self.adapter)]
        identities = {}
        for source, snapshot in snapshots:
            content = source.read_bytes()
            snapshot.write_bytes(content)
            identities[snapshot.name] = {"source": str(source), "sha256": hashlib.sha256(content).hexdigest()}
        self.device = device
        self.timeout = timeout
        write_json(
            output / "manifest.json", {
                "snapshots": identities,
                "python": sys.executable,
                "python_version": sys.version.split()[0],
                "requested_device": device,
            })

    def run(self, name, mode, checkpoint=None, *, dump_ir=False):
        folder = self.output / name
        folder.mkdir()
        result = folder / "tensors.json"
        cmd = [
            sys.executable,
            "-B",
            str(self.adapter),
            "--case",
            str(self.case),
            "--mode",
            mode,
            "--device",
            self.device,
            "--result",
            str(result),
        ]
        if checkpoint is not None:
            cmd.extend(["--checkpoint", checkpoint])
        env = dict(os.environ, TRITON_CACHE_DIR=str(self.output / "triton-cache"))
        if dump_ir:
            env.update(
                TRITON_DEBUG="1",
                TRITON_KERNEL_DUMP="1",
                TRITON_DUMP_DIR=str(folder / "ir"),
                TRITON_CACHE_DIR=str(folder / "triton-cache"),
            )
        write_json(folder / "request.json", {
            "argv": cmd,
            "triton_cache_dir": env["TRITON_CACHE_DIR"],
            "ir_requested": dump_ir,
        })
        try:
            with (folder / "adapter.log").open("wb") as log:
                subprocess.run(cmd, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=self.timeout,
                               check=True)
        except subprocess.TimeoutExpired as exc:
            raise TriageError(f"{name}: adapter timed out, see {folder / 'adapter.log'}") from exc
        except subprocess.CalledProcessError as exc:
            raise TriageError(f"{name}: adapter exited {exc.returncode}, see {folder / 'adapter.log'}") from exc
        reply = read_json(result)
        if not isinstance(reply, dict) or not isinstance(reply.get("tensors"), dict):
            raise TriageError(f"{name}: adapter must return a tensors object")
        return {k: Tensor.load(v) for k, v in reply["tensors"].items()}


def tensor(tensors, name):
    if name not in tensors:
        raise TriageError(f"Adapter result is missing checkpoint {name!r}")
    return tensors[name]


def diagnose(runner, checks, repeats, dump_ir):
    final = checks[-1]
    golden = runner.run("reference", "reference")
    for check in checks:
        tensor(golden, check.name)
    results = []
    exact = Check("unmodified_output", equal_nan=True)
    original = None
    stable = True
    for i in range(repeats):
        name = f"repeat-{i + 1:02}"
        out = tensor(runner.run(name, "device"), final.name)
        if original is None:
            original = out
        elif stable:
            stable = compare(original, out, exact)["match"]
        results.append({"run": name, **compare(golden[final.name], out, final)})

    passes = sum(r["match"] for r in results)
    report = {"replays": results, "passed": passes, "failed": repeats - passes, "probes": []}
    if passes:
        return {**report, "status": "pass" if passes == repeats else "intermittent"}
    if not stable:
        return {**report, "status": "unstable_output"}

    first, last = final.name, None
    for i, check in enumerate(checks[:-1]):
        name = f"probe-{i + 1:02}"
        reply = runner.run(name, "device", check.name)
        unmodified = compare(original, tensor(reply, final.name), exact)
        if not unmodified["match"]:
            report["probes"].append({"run": name, "checkpoint": check.name, "output_changed": unmodified})
            return {**report, "status": "probe_changed_output", "last_matching": last}
        diff = compare(golden[check.name], tensor(reply, check.name), check)
        report["probes"].append({"run": name, "checkpoint": check.name, **diff})
        if not diff["match"]:
            first = check.name
            break
        last = check.name

    report.update(status="localized", last_matching=last, first_divergent=first)
    if dump_ir:
        try:
            captured = tensor(runner.run("capture", "device", None if first == final.name else first, dump_ir=True),
                              final.name)
            ir_root = runner.output / "capture" / "ir"
            filenames = sorted(str(p.relative_to(runner.output)) for p in ir_root.rglob("*") if p.is_file())
            report["ir_capture"] = {
                "artifacts": filenames,
                "output_matches_replay": compare(original, captured, exact)["match"],
            }
        except (TriageError, OSError, ValueError, OverflowError) as exc:
            report["ir_capture"] = {"error": str(exc)}
    return report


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


if __name__ == "__main__":
    sys.exit(main())
