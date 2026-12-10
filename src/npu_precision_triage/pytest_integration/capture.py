"""Opt-in pytest capture for replayable numerical comparisons."""

from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import sys

import pytest

from ..core.compare import compare
from ..core.models import Check, Tensor, TriageError, load_checks, write_json


class PrecisionMismatch(AssertionError):
    """The configured numerical comparison failed."""


def runtime_metadata():
    packages = {}
    for name in ("pytest", "torch", "torch-npu", "triton", "triton-ascend"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    return {
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "packages": packages,
        "ascend_home": os.environ.get("ASCEND_HOME_PATH"),
    }


def pack_tensor(value):
    """Encode a small PyTorch tensor, including its original layout."""
    dtype = str(value.dtype).removeprefix("torch.")
    flat = value.detach().cpu().reshape(-1)
    values = flat.numpy().tolist() if dtype == "uint64" else flat.tolist()
    for i, element in enumerate(values):
        if isinstance(element, float) and not math.isfinite(element):
            values[i] = "nan" if math.isnan(element) else "inf" if element > 0 else "-inf"
    result = {
        "dtype": dtype,
        "shape": list(value.shape),
        "strides": list(value.stride()),
        "storage_offset": value.storage_offset(),
        "values": values,
    }
    Tensor.load(result)
    return result


class PrecisionCapture:

    def __init__(self, nodeid, device, output):
        self.nodeid = nodeid
        self.device = device
        self.output = output
        self.case = None
        self.adapter = None
        self.final = Check("output")

    def set_case(self, inputs, *, checks=None, adapter=None):
        """Freeze the real inputs before execution; adapter paths are relative to the test checkout."""
        if self.case is not None or not isinstance(inputs, dict):
            raise TriageError("Set one input object per test case")
        if adapter is not None and not isinstance(adapter, (str, Path)):
            raise TriageError("Adapter must be a path relative to the test checkout")
        case = {
            "name": self.nodeid,
            "input": inputs,
            "checks": [{
                "name": "output"
            }] if checks is None else checks,
        }
        final = load_checks(case)[-1]
        self.case = json.loads(json.dumps(case, allow_nan=False))
        self.final = final
        self.adapter = str(adapter) if adapter is not None else None
        if self.output is not None:
            write_json(self.output / "case.json", self.case)

    def assert_output(self, actual, expected):
        """Record the declared comparison and raise a typed numerical failure."""
        actual = actual if isinstance(actual, dict) else pack_tensor(actual)
        expected = expected if isinstance(expected, dict) else pack_tensor(expected)
        difference = compare(Tensor.load(expected), Tensor.load(actual), self.final)
        if not difference["match"]:
            if self.output is not None:
                write_json(self.output / "observation.json", {
                    "actual": actual,
                    "expected": expected,
                    "comparison": difference,
                })
            raise PrecisionMismatch(f"{self.nodeid}: {difference}")


def pytest_addoption(parser):
    group = parser.getgroup("precision-capture")
    group.addoption("--precision-output", type=Path, help="Directory for one selected case's capture")
    group.addoption("--precision-device", default="npu", help="Device exposed by the precision_capture fixture")


def pytest_collection_finish(session):
    directory = session.config.getoption("--precision-output")
    if directory is None:
        return
    if len(session.items) != 1:
        raise pytest.UsageError("Precision capture requires exactly one selected test")
    if getattr(session.config.option, "numprocesses", 0):
        raise pytest.UsageError("Precision capture requires serial pytest execution")
    directory.mkdir(parents=True, exist_ok=True)


@pytest.fixture
def precision_capture(request):
    capture = PrecisionCapture(request.node.nodeid, request.config.getoption("--precision-device"),
                               request.config.getoption("--precision-output"))
    request.node._npu_precision_capture = capture
    return capture


def _safe_assert_option(value):
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    return repr(value)[:200]


def _capture_torch_assert_close(item, actual, expected, kwargs, error):
    try:
        actual_data = pack_tensor(actual)
        expected_data = pack_tensor(expected)
    except Exception as exc:
        item._npu_precision_capture_error = str(exc)
        return

    capture = getattr(item, "_npu_precision_capture", None)
    if capture is not None and capture.case is not None:
        check = capture.final
    else:
        def tolerance(name):
            value = kwargs.get(name)
            return float(value) if type(value) in (int, float) and math.isfinite(value) and value >= 0 else 0.0

        check = Check("output", atol=tolerance("atol"), rtol=tolerance("rtol"),
                      equal_nan=kwargs.get("equal_nan") is True)
    difference = compare(Tensor.load(expected_data), Tensor.load(actual_data), check)
    if difference.get("match"):
        difference["match"] = False
        difference["reason"] = "torch.testing.assert_close raised"
    observation = {
        "actual": actual_data,
        "expected": expected_data,
        "comparison": difference,
        "source": "torch.testing.assert_close",
        "torch_assert": {
            name: _safe_assert_option(kwargs.get(name))
            for name in ("atol", "rtol", "equal_nan", "check_dtype", "check_device", "check_stride")
            if name in kwargs
        },
        "assertion_message": str(error)[:2000],
    }
    item._npu_precision_observation = True
    item._npu_precision_assert_observation = observation


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    directory = item.config.getoption("--precision-output")
    if directory is None:
        return
    try:
        import torch
        namespace = torch.testing
        original = namespace.assert_close
    except (ImportError, AttributeError):
        return

    patch = pytest.MonkeyPatch()

    def capture_assert_close(actual, expected, *args, **kwargs):
        try:
            return original(actual, expected, *args, **kwargs)
        except AssertionError as exc:
            _capture_torch_assert_close(item, actual, expected, kwargs, exc)
            raise

    patch.setattr(namespace, "assert_close", capture_assert_close)
    item._npu_precision_assert_patch = patch


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item):
    patch = getattr(item, "_npu_precision_assert_patch", None)
    if patch is not None:
        patch.undo()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    directory = item.config.getoption("--precision-output")
    if directory is None or (report.when != "call" and report.passed):
        return
    directory.mkdir(parents=True, exist_ok=True)
    capture = getattr(item, "_npu_precision_capture", None)
    status = report.outcome
    observation = getattr(item, "_npu_precision_assert_observation", None)
    if report.failed and observation is not None:
        write_json(directory / "observation.json", observation)
    if report.failed and (
        (call.excinfo is not None and call.excinfo.errisinstance(PrecisionMismatch))
        or getattr(item, "_npu_precision_observation", False)
    ):
        status = "precision_failure"
    data = {
        "nodeid": item.nodeid,
        "phase": report.when,
        "status": status,
        "detail": report.longreprtext[-6000:],
        "adapter": capture.adapter if capture else None,
        "capture_error": getattr(item, "_npu_precision_capture_error", None),
        "test_source_sha256": sha256(item.path.read_bytes()).hexdigest(),
        "runtime": runtime_metadata(),
    }
    write_json(directory / "pytest.json", data)


if __name__ == "__main__":
    sys.path.insert(1, str(Path.cwd()))
    sys.modules.setdefault("pytest_capture", sys.modules[__name__])
    sys.exit(pytest.main(sys.argv[1:], plugins=[sys.modules[__name__]]))
