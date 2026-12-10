# NPU precision triage

Replay a fixed input against an independent reference, classify the output
failure, and report the first divergent **observable checkpoint**. The CLI uses
Python 3.9+ and the standard library. The included device adapter uses
Triton-Ascend, PyTorch, and torch-npu in an initialized Ascend runtime.

## Project layout

The source package separates the replay core, compiler IR capture, and pytest
integration. Root-level triage.py, diagnose.py, compiler_ir.py, and
pytest_capture.py remain compatibility entry points for existing workflows.
New compiler analyses can be added under
src/npu_precision_triage/compiler/analysis/ without coupling their rules to
pytest execution.

Install the package with python -m pip install -e . to expose the npu-precision-triage
and npu-precision-diagnose command-line entry points.

## Run the cast example

From the repository root, with the NPU runtime initialized:

```bash
python triage.py \
  --case examples/cast/case.json \
  --adapter cast_adapter.py \
  --device npu:0 --repeat 3 --dump-ir --output /tmp/precision-cast-raw
```

The case defines a saturation contract: negative inputs produce zero. The
device adapter first uses a direct cast, whose behavior for out-of-range
values is target-dependent. On toolchains where it disagrees with the
reference, the report should identify `before_cast` as matching and `output`
as the first divergence. To confirm the fix, copy the case JSON, set
`input.clamp` to `true`, and run again with a new output directory.

The output directory contains the frozen case and adapter, `manifest.json`
with their SHA-256 hashes, each process's log and tensors, and `result.json`
with the comparisons. With `--dump-ir`, the capture run uses a separate
Triton cache and records the actual dump paths. An empty artifact list means
no IR was emitted. Check `output_matches_replay` before using a capture to
explain a mismatch.

Exit codes are 0 for a passing case, 1 for a numerical failure, and 2 for an
adapter or input error. For failing replays, `localized` identifies the interval
between `last_matching` and `first_divergent`. A mix of passes and failures,
different outputs across failing replays, or a probe that changes the final
output is reported separately. A checkpoint report is evidence about a
runtime boundary. Attribution to a specific compiler pass needs a controlled
comparison or a smaller reproducer.

## Add an operator

1. Capture the actual failing input in a case JSON, including layout parameters
   the adapter needs to reconstruct it. Add checkpoints in execution order,
   with `output` last. Each checkpoint accepts float `atol`, `rtol`, and
   `equal_nan`; integer and boolean comparisons use exact values.
2. Implement a trusted, self-contained Python adapter. The CLI snapshots it
   into each run and calls it as a separate process with `--mode reference`
   or `--mode device`, `--case`, `--device`, and `--result`. The reference
   emits every named checkpoint, while device runs always emit `output`
   and emit the requested intermediate when given `--checkpoint NAME`.
3. Write the result JSON with a `tensors` object. Each item uses a dtype, shape,
   and flattened values. Use JSON integers for integer values, including
   `uint64`, and `"nan"`, `"inf"`, or `"-inf"` for nonfinite floats.

```json
{"tensors": {"output": {"dtype": "uint64", "shape": [2], "values": [0, 18446744073709551360]}}}
```

Keep each fixture small enough to replay and inspect. The adapter can include
toolchain and device details under `metadata`; they are saved in its raw result.

## Host-only tests

```bash
python -m unittest discover -s tests -t . -p 'test_*.py'
```

The pytest integration tests run when pytest is installed.

## Start from an existing pytest failure

Activate the test checkout's usual Python and Ascend environment. Run the new
driver with one full node ID. The interpreter must have pytest installed.

```bash
python diagnose.py \
  --repo /path/to/test-checkout \
  --node-id 'tests/test_op.py::test_op[params]' \
  --device npu:0 --repeat 3 --dump-ir --output /tmp/precision-pytest-001
```

The driver runs a serial pytest subprocess and saves its log, outcome, test
source hash, and available runtime package versions. It recognizes failed
`torch.testing.assert_close` calls and records the compared tensors automatically.
For deterministic replay, also opt in to the `precision_capture` fixture and call
`set_case` before the operator to freeze its real inputs; the original
`assert_close` call can remain unchanged. Without a frozen case, the report is
`case_required` and retains the comparison evidence. Compiler exceptions such as
`MLIRCompilationError` are classified as `compile_failure` with key diagnostics
copied into `result.json`. `--dump-ir` applies to the initial pytest compilation and adapter replays, each
with an isolated Triton cache. When it finds a saved `bishengir-compile` command,
the driver replays it with `--mlir-print-ir-after-all` and stores the per-pass IR
tree under `bishengir-pass-ir/`. A compact transition summary compares adjacent
module-level snapshots and records changed lines with short previews. This
compile-only replay does not rerun pytest.

When the backend prints `[DEBUG] cmd list` or `[DEBUG] cmd_list` lines, the
driver copies those invocations into `compiler_commands` in `result.json` and
records the pass-dump status, command log, and IR artifact paths in
`bishengir_pass_ir`.

For a PlanMemory `memref.alloc` read-before-write failure, `compiler_analysis`
records the reported pass and diagnostic. That pass is the observed failure
point; inspect the saved MLIR to trace the allocation's writers and first
consumer before deciding which lowering pass introduced the invalid dataflow.

A shared helper in the test checkout can call these methods for a family of
cases.

```python
from pytest_capture import pack_tensor

def test_op(precision_capture):
    x = make_input()
    precision_capture.set_case(
        {"x": pack_tensor(x)},
        checks=[{"name": "output", "atol": 1e-5, "rtol": 1e-5}],
        adapter="replay/op_adapter.py",
    )
    expected = golden(x)
    actual = run_op(x, device=precision_capture.device)
    precision_capture.assert_output(actual, expected)
```

Keep the original test's tolerance and reference contract when adapting a
comparison. `pack_tensor` captures flattened values and original shape, dtype,
strides, and storage offset. The adapter reconstructs the input layout and
consumes the case's `input` object. For a small host-side input or output, a
tensor object in the JSON format described above works without PyTorch.

An adapter registered by a fixture must live under the test checkout. An
explicit `--adapter /path/to/adapter.py` overrides that registration. Both the
selected pytest and the adapter execute trusted local Python code. The replay
adapter uses the same protocol as `triage.py` and provides every declared
reference checkpoint. Add checkpoints before a suspected operation to narrow
the failing interval.

`result.json` includes both subprocess argument lists and the paths to their
reports. A captured assertion without a replay adapter yields `adapter_required` and
preserves the inputs and mismatch. A captured native `torch.testing.assert_close`
failure without `set_case` yields `case_required`. Compiler errors are reported as
`compile_failure`; unrelated pytest failures remain `pytest_failure`. For a
localized replay, the driver verifies its reference and raw result against the
values captured in pytest before publishing the checkpoint at the top level.
Different reference or device values are explicitly reported. Exit codes are 0
for pass or skip, 1 for an observed numerical failure, and 2 for a test or driver
error.

## Automatic run on an Ascend host

Copy config/runtime.example.sh to config/runtime.local.sh and fill in the
conda setup script, conda environment name, and CANN set_env script for that
host. The local runtime file is ignored by Git. Do not put hostnames, account
names, passwords, or machine-specific paths in tracked files.

scripts/run_triage_batch.sh initializes Conda and CANN, enables the requested
compiler debug variables, collects pytest nodes from one Python test file, and
runs each node serially through diagnose.py. Each node gets its own output
directory; summary.json records the final status and report paths.

Example invocation:

scripts/run_triage_batch.sh --repo /path/to/test-checkout --test-file path/inside/repo/test_op.py --output /path/to/new-run --device npu:0 --repeat 3 --dump-ir

Precision replay still needs a frozen case and a replay adapter. Tests can
register these through precision_capture.set_case; compile failures need no
adapter to collect the compiler command and per-pass IR.
