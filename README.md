# NPU precision triage

Replay a fixed input against an independent reference, classify the output
failure, and report the first divergent **observable checkpoint**. The CLI uses
Python 3.9+ and the standard library. The included device adapter uses
Triton-Ascend, PyTorch, and torch-npu in an initialized Ascend runtime.

## Run the cast example

From the repository root, with the NPU runtime initialized:

```bash
python triage.py \
  --case cast_case.json \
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
python -m unittest discover -s . -p 'test_*.py'
```
