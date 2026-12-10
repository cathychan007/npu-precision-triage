import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from triage import Check, Tensor, compare, main, write_json

ADAPTER = """
import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--case", type=Path)
parser.add_argument("--result", type=Path)
parser.add_argument("--mode")
parser.add_argument("--device")
parser.add_argument("--checkpoint")
args = parser.parse_args()
kind = json.loads(args.case.read_text())["input"]["kind"]
run = args.result.parent.name

def tensor(dtype, value):
    return {"dtype": dtype, "shape": [1], "values": [value]}

value = 0
before = -382.5
if args.mode == "device":
    if kind == "error":
        raise SystemExit(3)
    if kind != "pass" and not (kind == "intermittent" and run == "repeat-02"):
        value = 2**64 - 256
    if kind == "unstable" and run == "repeat-02":
        value -= 1
    if args.checkpoint and kind == "probe_changed":
        value = 0
    if args.checkpoint and kind == "earlier_bad":
        before = -808.0
    if run == "capture":
        dump_dir = Path(os.environ["TRITON_DUMP_DIR"])
        dump_dir.mkdir()
        (dump_dir / "kernel.ttir").write_text("// synthetic IR fixture")
result = {"output": tensor("uint64", value)}
if args.mode == "reference" or args.checkpoint == "before_cast":
    result["before_cast"] = tensor("float32", before)
args.result.write_text(json.dumps({"tensors": result}))
"""


class TestCompare(unittest.TestCase):

    def test_uint64_difference_at_high_bits(self):
        want = Tensor("uint64", (1, ), [2**64 - 1])
        got = Tensor("uint64", (1, ), [2**64 - 2])
        result = compare(want, got, Check("output", atol=100))
        self.assertFalse(result["match"])
        self.assertEqual(result["samples"][0]["actual"], 2**64 - 2)

    def test_float_tolerance_and_nonfinite_policy(self):
        want = Tensor("float32", (3, ), [100.0, "nan", "-inf"])
        got = Tensor("float32", (3, ), [100.75, "nan", "-inf"])
        self.assertTrue(compare(want, got, Check("output", rtol=0.01, equal_nan=True))["match"])
        samples = compare(want, got, Check("output", rtol=0.01))["samples"]
        self.assertEqual([s["flat_index"] for s in samples], [1])


class TestTriage(unittest.TestCase):

    def run_case(self, kind, *, dump_ir=False):
        with TemporaryDirectory() as name:
            root = Path(name)
            case = root / "case.json"
            adapter = root / "adapter.py"
            out = root / "run output"
            write_json(case, {"input": {"kind": kind}, "checks": [{"name": "before_cast"}, {"name": "output"}]})
            adapter.write_text(ADAPTER, encoding="utf-8")
            args = ["--case", str(case), "--adapter", str(adapter), "--output", str(out), "--repeat", "2"]
            if dump_ir:
                args.append("--dump-ir")
            with contextlib.redirect_stdout(io.StringIO()):
                code = main(args)
            self.assertTrue((out / "manifest.json").is_file())
            return code, json.loads((out / "result.json").read_text())

    def test_localizes_to_output_and_captures_ir(self):
        code, report = self.run_case("bad_cast", dump_ir=True)
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "localized")
        self.assertEqual(report["last_matching"], "before_cast")
        self.assertEqual(report["first_divergent"], "output")
        self.assertEqual(report["replays"][0]["samples"][0]["actual"], 2**64 - 256)
        self.assertTrue(report["ir_capture"]["output_matches_replay"])
        self.assertEqual(report["ir_capture"]["artifacts"], [str(Path("capture/ir/kernel.ttir"))])

    def test_localizes_earlier_mismatch(self):
        code, report = self.run_case("earlier_bad")
        self.assertEqual(code, 1)
        self.assertEqual(report["first_divergent"], "before_cast")
        self.assertIsNone(report["last_matching"])

    def test_pass(self):
        code, report = self.run_case("pass")
        self.assertEqual(code, 0)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["probes"], [])

    def test_intermittent_and_unstable_outputs(self):
        for kind, expected in (("intermittent", "intermittent"), ("unstable", "unstable_output")):
            with self.subTest(kind=kind):
                code, report = self.run_case(kind)
                self.assertEqual(code, 1)
                self.assertEqual(report["status"], expected)
                self.assertNotIn("first_divergent", report)

    def test_probe_that_changes_output(self):
        code, report = self.run_case("probe_changed")
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "probe_changed_output")
        self.assertNotIn("first_divergent", report)

    def test_adapter_error_is_not_a_precision_failure(self):
        code, report = self.run_case("error")
        self.assertEqual(code, 2)
        self.assertEqual(report["status"], "error")
        self.assertIn("adapter exited 3", report["error"])


if __name__ == "__main__":
    unittest.main()
