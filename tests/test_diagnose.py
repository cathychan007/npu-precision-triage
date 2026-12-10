import contextlib
import importlib.util
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from diagnose import main, select_node
from triage import TriageError

TEST_SOURCE = """
def record_case(precision_capture, variant="normal", adapter="adapter.py"):
    values = [-382.5]
    precision_capture.set_case(
        {"values": values, "variant": variant},
        checks=[{"name": "before_cast"}, {"name": "output"}],
        adapter=adapter,
    )
    values[0] = 0.0
    precision_capture.assert_output(
        {"dtype": "uint64", "shape": [1], "values": [2**64 - 256]},
        {"dtype": "uint64", "shape": [1], "values": [0]},
    )

def test_precision(precision_capture):
    record_case(precision_capture)

def test_missing_adapter(precision_capture):
    record_case(precision_capture, adapter=None)

def test_other_error():
    assert False, "ordinary assertion"

def test_changed_reference(precision_capture):
    record_case(precision_capture, variant="wrong_gold")

def test_changed_replay(precision_capture):
    record_case(precision_capture, variant="wrong_npu")
"""

ADAPTER = """
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--case", type=Path)
parser.add_argument("--result", type=Path)
parser.add_argument("--mode")
parser.add_argument("--device")
parser.add_argument("--checkpoint")
args = parser.parse_args()
inputs = json.loads(args.case.read_text())["input"]

def tensor(dtype, value):
    return {"dtype": dtype, "shape": [1], "values": [value]}

if args.mode == "reference":
    value = 1 if inputs["variant"] == "wrong_gold" else 0
else:
    value = (2**64 - 768) if inputs["variant"] == "wrong_npu" else (2**64 - 256)
tensors = {"output": tensor("uint64", value)}
if args.mode == "reference" or args.checkpoint:
    tensors["before_cast"] = tensor("float32", inputs["values"][0])
args.result.write_text(json.dumps({"tensors": tensors}))
"""


class TestNodeSelection(unittest.TestCase):

    def test_rejects_node_outside_checkout(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            repo = root / "repo"
            repo.mkdir()
            (root / "outside.py").touch()
            with self.assertRaises(TriageError):
                select_node(repo, "../outside.py::test_example")


@unittest.skipUnless(importlib.util.find_spec("pytest"), "integration tests require pytest")
class TestPytestDiagnose(unittest.TestCase):

    def run_diagnosis(self, case):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "test checkout"
            repo.mkdir()
            (repo / "test_operator.py").write_text(TEST_SOURCE, encoding="utf-8")
            (repo / "adapter.py").write_text(ADAPTER, encoding="utf-8")
            out = root / "output"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = main([
                    "--repo",
                    str(repo),
                    "--node-id",
                    f"test_operator.py::{case}",
                    "--output",
                    str(out),
                    "--repeat",
                    "2",
                    "--device",
                    "cpu",
                ])
            report = json.loads((out / "result.json").read_bytes())
            if (out / "capture" / "case.json").is_file():
                snapshot = json.loads((out / "capture" / "case.json").read_bytes())
                self.assertEqual(snapshot["input"]["values"], [-382.5])
            self.assertTrue((out / "pytest.log").is_file())
            pytest_report = json.loads((out / "capture" / "pytest.json").read_bytes())
            self.assertEqual(len(pytest_report["test_source_sha256"]), 64)
            self.assertIn("pytest", pytest_report["runtime"]["packages"])
            return rc, report

    def test_localizes_captured_uint64_failure(self):
        rc, report = self.run_diagnosis("test_precision")
        self.assertEqual(rc, 1, report)
        self.assertEqual(report["status"], "localized", report)
        self.assertEqual(report["last_matching"], "before_cast")
        self.assertEqual(report["first_divergent"], "output")

    def test_missing_adapter_retains_evidence(self):
        rc, report = self.run_diagnosis("test_missing_adapter")
        self.assertEqual(rc, 1, report)
        self.assertEqual(report["status"], "adapter_required")
        self.assertIn("observation", report)

    def test_ordinary_assertion_is_not_a_precision_failure(self):
        rc, report = self.run_diagnosis("test_other_error")
        self.assertEqual(rc, 2, report)
        self.assertEqual(report["status"], "pytest_failure")
        self.assertNotIn("observation", report)

    def test_different_reference_or_replay_limits_localization(self):
        for case, expected in (("test_changed_reference", "reference_mismatch"), ("test_changed_replay",
                                                                                  "replay_changed_output")):
            with self.subTest(case=case):
                rc, report = self.run_diagnosis(case)
                self.assertEqual(rc, 1, report)
                self.assertEqual(report["status"], expected, report)
                self.assertNotIn("first_divergent", report)


if __name__ == "__main__":
    unittest.main()
