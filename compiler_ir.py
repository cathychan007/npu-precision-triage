"""Capture every MLIR pass boundary from a saved BishengIR command."""

import difflib
import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


def _is_within(path, root):
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def capture_bishengir_pass_ir(commands, output, cwd, timeout):
    """Replay captured compiler commands with MLIR after-all printing enabled."""
    candidates = [
        item for item in commands
        if item.get("tool") == "bishengir-compile"
    ]
    if not candidates:
        return {"status": "unavailable", "reason": "no_bishengir_compile_command"}

    output = Path(output).resolve()
    root = output / "bishengir-pass-ir"
    root.mkdir(parents=True, exist_ok=True)
    env_root = Path(sys.prefix).resolve()
    results = []
    all_artifacts = []
    started = 0

    for index, item in enumerate(candidates, start=1):
        folder = root / f"compile-{index:02d}"
        tree = folder / "ir-tree"
        log_path = folder / "compiler.log"
        folder.mkdir(parents=True, exist_ok=True)
        result = {
            "log": str(log_path.relative_to(output)),
            "ir_root": str(tree.relative_to(output)),
        }
        try:
            original = shlex.split(item.get("command", ""))
            if len(original) < 2:
                raise ValueError("empty compiler command")
            executable_arg = Path(original[0])
            if not executable_arg.is_absolute():
                found = shutil.which(original[0])
                if not found:
                    raise ValueError("bishengir-compile executable was not found")
                executable_arg = Path(found)
            executable = executable_arg.resolve()
            if (executable.name != "bishengir-compile" or not executable.is_file()
                    or not _is_within(executable, env_root)):
                raise ValueError(
                    "compiler is not bishengir-compile inside the active Python environment"
                )

            inputs = []
            for arg in original[1:]:
                if not arg.endswith((".mlir", ".ttadapter")):
                    continue
                candidate = Path(arg)
                candidate = candidate if candidate.is_absolute() else Path(cwd) / candidate
                candidate = candidate.resolve()
                if candidate.is_file():
                    inputs.append(candidate)
            if not inputs or not _is_within(inputs[0], output):
                raise ValueError("no saved compiler input inside the diagnosis output")

            argv = []
            skip_value = False
            for arg in original:
                if skip_value:
                    skip_value = False
                    continue
                if arg == "--mlir-print-ir-tree-dir":
                    skip_value = True
                    continue
                if (arg == "--mlir-print-ir-after-failure"
                        or arg == "--mlir-print-ir-after-all"
                        or arg == "--mlir-disable-threading"
                        or arg.startswith("--mlir-print-ir-tree-dir=")):
                    continue
                argv.append(arg)

            if "-o" in argv:
                output_arg = argv.index("-o") + 1
                if output_arg == len(argv):
                    raise ValueError("compiler command has -o without an output path")
                argv[output_arg] = str(folder / "kernel.o")
            else:
                argv.extend(["-o", str(folder / "kernel.o")])
            argv.extend([
                "--mlir-print-ir-after-all",
                f"--mlir-print-ir-tree-dir={tree}",
                "--mlir-disable-threading",
            ])

            result["input"] = str(inputs[0].relative_to(output))
            result["argv"] = argv
            started += 1
            with log_path.open("wb") as log:
                completed = subprocess.run(
                    argv,
                    cwd=cwd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                    check=False,
                )
            result["exit_code"] = completed.returncode
        except subprocess.TimeoutExpired:
            result["error"] = f"compiler timed out after {timeout:g} seconds"
        except (OSError, ValueError) as exc:
            result["error"] = str(exc)

        artifacts = sorted(
            str(path.relative_to(output))
            for path in tree.rglob("*.mlir") if path.is_file()
        ) if tree.exists() else []
        result["ir_file_count"] = len(artifacts)
        summary_path = _module_transition_summary(tree, folder, output)
        if summary_path:
            result["transition_summary"] = str(summary_path.relative_to(output))
        all_artifacts.extend(artifacts)
        results.append(result)

    return {
        "status": "captured" if all_artifacts else ("failed" if started else "unavailable"),
        "ir_file_count": len(all_artifacts),
        "artifacts": all_artifacts,
        "commands": results,
    }


def _module_transition_summary(tree, folder, output):
    """Summarize changed adjacent module-level pass snapshots."""
    module_dir = tree / "builtin_module_no-symbol-name"
    if not module_dir.is_dir():
        return None
    snapshots = []
    for path in module_dir.glob("*.mlir"):
        if re.match(r"\d+_\d+_", path.stem):
            continue
        match = re.fullmatch(r"(\d+)_(.+)", path.stem)
        if match:
            snapshots.append((int(match.group(1)), match.group(2), path))
    snapshots.sort(key=lambda item: item[0])
    transitions = []
    for before, after in zip(snapshots, snapshots[1:]):
        left = before[2].read_text(encoding="utf-8", errors="replace").splitlines()
        right = after[2].read_text(encoding="utf-8", errors="replace").splitlines()
        added, removed = [], []
        for line in difflib.unified_diff(left, right, n=0, lineterm=""):
            if line.startswith(("+++", "---")):
                continue
            if line.startswith("+"):
                added.append(line[1:])
            elif line.startswith("-"):
                removed.append(line[1:])
        if added or removed:
            transitions.append({
                "before": {"pass": before[1], "ir": str(before[2].relative_to(output))},
                "after": {"pass": after[1], "ir": str(after[2].relative_to(output))},
                "added_lines": len(added), "removed_lines": len(removed),
                "sample_added": added[:8], "sample_removed": removed[:8],
            })
    path = folder / "pass-transition-summary.json"
    path.write_text(json.dumps({
        "status": "captured" if transitions else "no_changes_detected",
        "scope": "adjacent module-level pass snapshots",
        "snapshot_count": len(snapshots),
        "changed_transition_count": len(transitions),
        "transitions": transitions,
    }, indent=2) + "\n", encoding="utf-8")
    return path
