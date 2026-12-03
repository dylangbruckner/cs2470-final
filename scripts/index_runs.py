#!/usr/bin/env python3
"""Rebuild results/runs_index.csv from results/runs/*/.

One row per run x impl x shape (from result.json records).
If a run has no result.json, include a row with just meta + status fields.

Idempotent: always overwrites the output from scratch.
No external dependencies (stdlib only).
"""

import csv
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_DIR = os.path.join(REPO_ROOT, "results", "runs")
OUTPUT = os.path.join(REPO_ROOT, "results", "runs_index.csv")

# Meta fields we always include
META_FIELDS = [
    "run_id", "kind", "exp_id", "cmd", "git_sha", "dirty", "submit_time",
]

# Status fields
STATUS_FIELDS = [
    "state", "exit_code", "start", "end", "node", "slurm_job_id", "attempt",
]

# Top-level result.json fields (non-record)
RESULT_TOP_FIELDS = [
    "schema_version", "env_drift", "noise_band",
]

# Per-record fields from result.json
RECORD_FIELDS = [
    "impl", "impl_version",
    "correct", "max_abs_err", "max_rel_err", "max_abs_err_vs_cuda",
    "median_us", "p10_us", "p90_us", "cv_of_medians",
    "n_trials", "n_reps",
    "bytes_min", "gbps", "pct_measured_bw",
    "cuda_median_us", "cuda_cv_of_medians",
    "speedup_vs_cuda_inrun", "speedup_min", "speedup_max", "speedup_vs_best",
]
# Nested fields excluded from CSV (too large): trials_us, cuda_trials_us,
# trial_medians_us, cuda_trial_medians_us

# Shape sub-fields (flattened as shape_B, shape_D, etc.)
SHAPE_FIELDS = ["B", "D", "L", "N", "dtype"]


def load_json(path):
    """Load a JSON file, returning None if missing or invalid."""
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def flatten_shape(shape_dict):
    """Flatten shape dict into shape_X keys."""
    out = {}
    if shape_dict:
        for k in SHAPE_FIELDS:
            out[f"shape_{k}"] = shape_dict.get(k, "")
    return out


def build_rows():
    """Walk all run directories and build rows."""
    rows = []

    if not os.path.isdir(RUNS_DIR):
        print(f"No runs directory at {RUNS_DIR}", file=sys.stderr)
        return rows

    run_dirs = sorted(d for d in os.listdir(RUNS_DIR)
                      if os.path.isdir(os.path.join(RUNS_DIR, d)))

    for run_id in run_dirs:
        run_path = os.path.join(RUNS_DIR, run_id)
        meta = load_json(os.path.join(run_path, "meta.json")) or {}
        status = load_json(os.path.join(run_path, "status.json")) or {}
        result = load_json(os.path.join(run_path, "result.json"))

        # Base row: meta + status fields
        base = {}
        for f in META_FIELDS:
            base[f] = meta.get(f, "")
        for f in STATUS_FIELDS:
            base[f] = status.get(f, "")

        # Also pull any extra meta fields not in the fixed list (gpu_model, etc.)
        for k, v in meta.items():
            if k not in base and not isinstance(v, (dict, list)):
                base[k] = v

        if result and "records" in result and result["records"]:
            # One row per record
            for f in RESULT_TOP_FIELDS:
                base[f] = result.get(f, "")

            for rec in result["records"]:
                row = dict(base)
                for f in RECORD_FIELDS:
                    row[f] = rec.get(f, "")
                row.update(flatten_shape(rec.get("shape")))
                rows.append(row)
        else:
            # No result.json or no records: single row with just meta+status
            if result:
                for f in RESULT_TOP_FIELDS:
                    base[f] = result.get(f, "")
            rows.append(base)

    return rows


def collect_all_columns(rows):
    """Collect all column names in a stable order."""
    # Start with the known columns in order
    ordered = []
    for f in META_FIELDS:
        ordered.append(f)
    for f in STATUS_FIELDS:
        ordered.append(f)
    for f in RESULT_TOP_FIELDS:
        ordered.append(f)
    for f in RECORD_FIELDS:
        ordered.append(f)
    for f in SHAPE_FIELDS:
        ordered.append(f"shape_{f}")

    seen = set(ordered)
    # Add any extra columns from the rows (e.g. extra meta fields)
    extras = []
    for row in rows:
        for k in row:
            if k not in seen:
                extras.append(k)
                seen.add(k)
    extras.sort()
    return ordered + extras


def main():
    rows = build_rows()
    if not rows:
        print("No runs found.", file=sys.stderr)
        # Write an empty CSV with just headers
        columns = (META_FIELDS + STATUS_FIELDS + RESULT_TOP_FIELDS
                   + RECORD_FIELDS + [f"shape_{f}" for f in SHAPE_FIELDS])
        with open(OUTPUT, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
        print(f"Wrote {OUTPUT} (0 rows)")
        return

    columns = collect_all_columns(rows)

    with open(OUTPUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"Wrote {OUTPUT} ({len(rows)} rows, {len(columns)} columns)")


if __name__ == "__main__":
    main()
