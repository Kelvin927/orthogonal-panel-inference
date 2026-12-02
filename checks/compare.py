"""Field-complete, prespecified comparisons for archived numerical replay."""

import csv
import math
from collections import Counter
from pathlib import Path

ABS_TOL = 1e-10
REL_TOL = 1e-8
DIAGNOSTIC_HASHES = {"m_coefficient_sha256", "l_coefficient_sha256"}
EXACT_FIELDS = {"n", "units", "scenario", "signature", "kappa", "rho", "replication", "method",
                "covered", "all_ranks_correct", "fold", "training_units", "evaluation_units", "rank",
                "training_index_sha256", "evaluation_index_sha256", "repetitions", "replications"}


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def same_number(left, right):
    """Treat matching structural missing values separately from finite floats."""
    left = "" if left is None else str(left)
    right = "" if right is None else str(right)
    if not left or not right:
        return left == right, 0.0
    a, b = float(left), float(right)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b), 0.0
    if not math.isfinite(a) or not math.isfinite(b):
        return a == b, 0.0
    return abs(a-b) <= ABS_TOL + REL_TOL*abs(b), abs(a-b)


def compare_rows(actual, expected, keys):
    """Compare all rows and fields; retain every discrepancy, including hashes."""
    def key(row):
        return tuple(str(row[name]) for name in keys)
    duplicate_actual = [k for k,v in Counter(key(row) for row in actual).items() if v > 1]
    duplicate_expected = [k for k,v in Counter(key(row) for row in expected).items() if v > 1]
    a, b = {key(row):row for row in actual}, {key(row):row for row in expected}
    failures = []
    hashes = []
    maximum = 0.0
    checked = 0
    for identity in sorted(a.keys() & b.keys()):
        x, y = a[identity], b[identity]
        if set(x) != set(y):
            failures.append(dict(key=identity, field="SCHEMA", actual=sorted(x), expected=sorted(y)))
        for field in sorted(x.keys() & y.keys()):
            checked += 1
            left, right = str(x[field]), str(y[field])
            if field in DIAGNOSTIC_HASHES:
                if left != right:
                    hashes.append(dict(key=identity, field=field, actual=left, expected=right))
                continue
            if field in EXACT_FIELDS:
                # CSV integers and JSON integer values use the same canonical
                # representation. Do not turn a different rank into closeness.
                okay = left == right
                difference = 0.0
            else:
                try:
                    okay, difference = same_number(x[field], y[field])
                except (ValueError, TypeError):
                    okay, difference = left == right, 0.0
            maximum = max(maximum, difference)
            if not okay:
                failures.append(dict(key=identity, field=field, actual=left, expected=right))
    return dict(passed=not failures and not duplicate_actual and not duplicate_expected and a.keys()==b.keys(),
        rows_compared=len(a.keys() & b.keys()), fields_compared=checked,
        missing_keys=sorted(b.keys()-a.keys()), unexpected_keys=sorted(a.keys()-b.keys()),
        duplicate_actual=duplicate_actual, duplicate_expected=duplicate_expected,
        failures=failures, coefficient_hash_mismatches=hashes,
        coefficients_byte_identical=not hashes, maximum_absolute_numeric_difference=maximum,
        absolute_tolerance=ABS_TOL, relative_tolerance=REL_TOL)
