"""Replay a float32-to-uint64 saturation contract on an Ascend NPU."""

import argparse
import json
import math
import struct
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def float32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def tensor(dtype, values):
    return {"dtype": dtype, "shape": [len(values)], "values": values}


def build_kernel():
    import triton
    global tl
    import triton.language as tl

    @triton.jit
    def cast_kernel(X, Y, Debug, n: tl.constexpr, BLOCK: tl.constexpr, CLAMP: tl.constexpr, EXPORT: tl.constexpr):
        i = tl.arange(0, BLOCK)
        x = tl.load(X + i, i < n, other=0.0)
        if EXPORT:
            tl.store(Debug + i, x, i < n)
        if CLAMP:
            x = tl.maximum(x, 0.0)
        tl.store(Y + i, x.to(tl.uint64), i < n)

    return cast_kernel


def run_device(values, clamp, checkpoint, device):
    import torch
    import torch_npu  # Registers the npu device with PyTorch.
    import triton

    device = torch.device(device)
    if device.type != "npu":
        raise ValueError(f"Expected an NPU device, got {device}")
    if device.index is not None:
        torch.npu.set_device(device.index)
    x = torch.tensor(values, dtype=torch.float32, device=device)
    result = torch.empty(x.shape, dtype=torch.uint64, device=device)
    probe = torch.empty_like(x) if checkpoint else x
    kernel = build_kernel()
    kernel[(1, )](x, result, probe, len(values), triton.next_power_of_2(len(values)), clamp, checkpoint is not None)
    observed = {"output": tensor("uint64", result.cpu().numpy().tolist())}
    if checkpoint:
        observed[checkpoint] = tensor("float32", probe.cpu().tolist())
    try:
        distribution = version("triton-ascend")
    except PackageNotFoundError:
        distribution = None
    return {
        "tensors": observed,
        "metadata": {
            "torch": torch.__version__,
            "torch_npu": getattr(torch_npu, "__version__", None),
            "triton": triton.__version__,
            "triton_ascend": distribution,
            "device_name": torch.npu.get_device_name(x.device),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("reference", "device"))
    parser.add_argument("--case", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--checkpoint", choices=("before_cast", ))
    args = parser.parse_args()
    case = json.loads(args.case.read_text(encoding="utf-8"))
    values = [float32(v) for v in case["input"]["values"]]
    clamp = case["input"].get("clamp", False)
    if type(clamp) is not bool or not 1 <= len(values) <= 1024:
        parser.error("Cast demo expects a boolean clamp option and 1 to 1024 inputs")
    if any(not math.isfinite(x) or x >= 2**64 for x in values):
        parser.error("Cast demo expects finite float32 input below 2**64")
    if args.mode == "reference":
        reply = {
            "tensors": {
                "before_cast": tensor("float32", values),
                "output": tensor("uint64", [int(max(0.0, x)) for x in values]),
            }
        }
    else:
        reply = run_device(values, clamp, args.checkpoint, args.device)
    args.result.write_text(json.dumps(reply, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
