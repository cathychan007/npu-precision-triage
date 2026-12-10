import json
import math
import re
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
