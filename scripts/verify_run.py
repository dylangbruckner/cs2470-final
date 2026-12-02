#!/usr/bin/env python3
"""Verify that summary statistics in result.json match the raw trial data.

Usage: verify_run.py <run_id>

Recomputes median, p10, p90, and gbps from raw trials_us and checks they
match the stored values within floating-point tolerance.  Also checks
bytes_min against the bytes model.

Exit 0 if everything matches, exit 1 otherwise.

Dependencies: stdlib + torch (for dtype sizes in the bytes model).
"""

import json
import math
import os
import statistics
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_DIR = os.path.join(REPO_ROOT, "results", "runs")

# Relative tolerance for floating-point comparisons
REL_TOL = 1e-4
ABS_TOL = 1e-6


def dtype_bytes(dtype_str):
    """Return bytes per element for a dtype string."""
    mapping = {
        "bf16": 2, "bfloat16": 2,
        "fp16": 2, "float16": 2,
        "fp32": 4, "float32": 4,
        "fp64": 8, "float64": 8,
    }
    return mapping.get(dtype_str, None)


def compute_bytes_min(shape):
    """Compute the minimum bytes transferred per the bytes model in PLAN.md s6.

    Bytes model (from bench.py spec):
      u, delta, z, out: each B*D*L elements in input dtype
      B_param, C: each B*N*L elements in input dtype
      A: D*N in float32
      D_param: D in float32
    """
    B = shape["B"]
    D = shape["D"]
    L = shape["L"]
    N = shape["N"]
    dt = shape.get("dtype", "bf16")
    elem = dtype_bytes(dt)
    if elem is None:
        return None

    # u, delta, z, out: 4 tensors of B*D*L
    bdl_bytes = 4 * B * D * L * elem
    # B_param, C: 2 tensors of B*N*L
    bnl_bytes = 2 * B * N * L * elem
    # A: D*N in fp32
    a_bytes = D * N * 4
    # D_param: D in fp32
    d_bytes = D * 4

    return bdl_bytes + bnl_bytes + a_bytes + d_bytes


def percentile(data, pct):
    """Compute the pct-th percentile using linear interpolation."""
    if not data:
        return 0.0
    s = sorted(data)
    n = len(s)
    if n == 1:
        return s[0]
    # Use the same method as Python's statistics (linear interpolation)
    idx = (pct / 100.0) * (n - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    frac = idx - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def close_enough(a, b, label=""):
    """Check if two numbers are close enough."""
    if a is None or b is None:
        return a == b
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    try:
        a = float(a)
        b = float(b)
    except (TypeError, ValueError):
        return a == b
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def verify_record(rec, noise_band, errors):
    """Verify one record's summary stats against trials_us."""
    trials = rec.get("trials_us", [])
    impl = rec.get("impl", "?")
    shape = rec.get("shape", {})
    shape_str = "B={} D={} L={} N={}".format(
        shape.get("B", "?"), shape.get("D", "?"),
        shape.get("L", "?"), shape.get("N", "?"))
    prefix = f"  [{impl} {shape_str}]"

    if not trials:
        errors.append(f"{prefix} no trials_us data")
        return

    # Recompute median
    computed_median = statistics.median(trials)
    stored_median = rec.get("median_us")
    if not close_enough(computed_median, stored_median):
        errors.append(
            f"{prefix} median_us: stored={stored_median}, computed={computed_median}")

    # Recompute p10 and p90
    computed_p10 = percentile(trials, 10)
    stored_p10 = rec.get("p10_us")
    if not close_enough(computed_p10, stored_p10):
        errors.append(
            f"{prefix} p10_us: stored={stored_p10}, computed={computed_p10}")

    computed_p90 = percentile(trials, 90)
    stored_p90 = rec.get("p90_us")
    if not close_enough(computed_p90, stored_p90):
        errors.append(
            f"{prefix} p90_us: stored={stored_p90}, computed={computed_p90}")

    # Recompute gbps
    bytes_min = rec.get("bytes_min")
    if bytes_min is not None and computed_median > 0:
        # gbps = bytes / (median_us * 1e-6) / 1e9 = bytes / median_us * 1e3 / 1e9
        # = bytes / median_us / 1e6  ... let's be precise:
        # time_s = median_us * 1e-6
        # gbps = bytes_min / time_s / 1e9
        computed_gbps = bytes_min / (computed_median * 1e-6) / 1e9
        stored_gbps = rec.get("gbps")
        if not close_enough(computed_gbps, stored_gbps):
            errors.append(
                f"{prefix} gbps: stored={stored_gbps}, computed={computed_gbps:.4f}")

    # Check bytes_min against the bytes model
    computed_bytes = compute_bytes_min(shape)
    if computed_bytes is not None and bytes_min is not None:
        if computed_bytes != bytes_min:
            errors.append(
                f"{prefix} bytes_min: stored={bytes_min}, model={computed_bytes}")
    elif computed_bytes is None and bytes_min is not None:
        errors.append(
            f"{prefix} could not compute bytes model (unknown dtype: {shape.get('dtype')})")


def main():
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <run_id>", file=sys.stderr)
        sys.exit(1)

    run_id = sys.argv[1]
    result_path = os.path.join(RUNS_DIR, run_id, "result.json")

    if not os.path.exists(result_path):
        print(f"Error: {result_path} not found", file=sys.stderr)
        sys.exit(1)

    with open(result_path) as f:
        result = json.load(f)

    records = result.get("records", [])
    if not records:
        print(f"Warning: no records in {result_path}")
        sys.exit(0)

    noise_band = result.get("noise_band", 0.02)
    errors = []

    for rec in records:
        verify_record(rec, noise_band, errors)

    if errors:
        print(f"FAIL: {len(errors)} verification error(s) in run {run_id}:")
        for e in errors:
            print(e)
        sys.exit(1)
    else:
        print(f"OK: {len(records)} record(s) verified in run {run_id}")
        sys.exit(0)


if __name__ == "__main__":
    main()
