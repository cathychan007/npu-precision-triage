import hashlib
import os
import subprocess
import sys
from pathlib import Path

from .compare import compare
from .models import Check, TriageError, Tensor, load_checks, read_json, write_json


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
