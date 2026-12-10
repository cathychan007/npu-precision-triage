import math

from .models import Check, FLOAT_DTYPES, NONFINITE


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
