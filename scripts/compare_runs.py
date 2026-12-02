#!/usr/bin/env python3
"""Compare two benchmark runs side by side.

Usage: compare_runs.py <run_a> <run_b>

Reads result.json from both runs and prints a per-shape table of timing
deltas, marking each as inside or outside the noise band.
"""

import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_DIR = os.path.join(REPO_ROOT, "results", "runs")


def load_result(run_id):
    """Load result.json for a run."""
    path = os.path.join(RUNS_DIR, run_id, "result.json")
    if not os.path.exists(path):
        print(f"Error: {path} not found", file=sys.stderr)
        sys.exit(1)
    with open(path) as f:
        return json.load(f)


def shape_key(rec):
    """Create a hashable key from a record's shape dict."""
    s = rec.get("shape", {})
    return (s.get("B"), s.get("D"), s.get("L"), s.get("N"), s.get("dtype"))


def shape_label(rec):
    """Human-readable shape string."""
    s = rec.get("shape", {})
    return "B={} D={} L={} N={} {}".format(
        s.get("B", "?"), s.get("D", "?"), s.get("L", "?"),
        s.get("N", "?"), s.get("dtype", "?"))


def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <run_a> <run_b>", file=sys.stderr)
        sys.exit(1)

    run_a, run_b = sys.argv[1], sys.argv[2]
    result_a = load_result(run_a)
    result_b = load_result(run_b)

    # Use the max noise_band from either run
    noise_a = result_a.get("noise_band", 0.02)
    noise_b = result_b.get("noise_band", 0.02)
    noise_band = max(noise_a, noise_b)

    # Index records by (impl, shape)
    def index_records(result):
        idx = {}
        for rec in result.get("records", []):
            key = (rec.get("impl", ""), shape_key(rec))
            idx[key] = rec
        return idx

    idx_a = index_records(result_a)
    idx_b = index_records(result_b)

    all_keys = sorted(set(idx_a.keys()) | set(idx_b.keys()))

    if not all_keys:
        print("No records to compare.")
        return

    # Print header
    print(f"Comparing: {run_a} (A) vs {run_b} (B)")
    print(f"Noise band: {noise_band:.1%}")
    print()

    hdr = "{:<8} {:<35} {:>10} {:>10} {:>10} {:>8} {}".format(
        "impl", "shape", "A (us)", "B (us)", "delta%", "delta", "verdict")
    print(hdr)
    print("-" * len(hdr))

    for key in all_keys:
        impl, sk = key
        rec_a = idx_a.get(key)
        rec_b = idx_b.get(key)

        label = shape_label(rec_a or rec_b)

        if rec_a is None:
            print(f"{impl:<8} {label:<35} {'N/A':>10} {rec_b['median_us']:>10.1f} {'':>10} {'':>8} only in B")
            continue
        if rec_b is None:
            print(f"{impl:<8} {label:<35} {rec_a['median_us']:>10.1f} {'N/A':>10} {'':>10} {'':>8} only in A")
            continue

        med_a = rec_a["median_us"]
        med_b = rec_b["median_us"]

        if med_a == 0:
            delta_pct = float("inf") if med_b != 0 else 0.0
        else:
            delta_pct = (med_b - med_a) / med_a

        delta_us = med_b - med_a
        abs_pct = abs(delta_pct)

        if abs_pct <= noise_band:
            verdict = "noise"
        elif delta_pct < 0:
            verdict = f"B faster ({abs_pct:.1%})"
        else:
            verdict = f"A faster ({abs_pct:.1%})"

        print(f"{impl:<8} {label:<35} {med_a:>10.1f} {med_b:>10.1f} {delta_pct:>+10.1%} {delta_us:>+8.1f} {verdict}")

    print()


if __name__ == "__main__":
    main()
