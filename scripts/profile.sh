#!/bin/bash
set -euo pipefail

# Profiling script per PLAN.md §11
# Usage: profile.sh <impl> <shape> <tag>

SSH_OPTS="-o BatchMode=yes -o ConnectTimeout=15"

if [[ $# -ne 3 ]]; then
    echo "Usage: $0 <impl> <shape> <tag>" >&2
    exit 1
fi

impl="$1"
shape="$2"
tag="$3"

NCU=/usr/local/cuda-13.0/bin/ncu

# Output goes to $RUN_DIR/ncu/ (set by caller), falling back to ./ncu/
OUT_DIR="${RUN_DIR:-.}/ncu"
mkdir -p "$OUT_DIR"

echo "==> Profiling impl=$impl shape=$shape tag=$tag -> $OUT_DIR"

# Run ncu profiling
$NCU --set full --import-source yes \
    -k regex:selective_scan \
    --launch-skip 5 --launch-count 1 \
    -f -o "$OUT_DIR/$tag" \
    python harness/bench.py --profile-only --impl "$impl"

# Export details page to CSV
echo "==> Exporting details CSV"
$NCU --import "$OUT_DIR/$tag.ncu-rep" --page details --csv > "$OUT_DIR/$tag.csv"

# Export raw page to CSV (for stall-reason breakdown)
echo "==> Exporting raw CSV"
$NCU --import "$OUT_DIR/$tag.ncu-rep" --page raw --csv > "$OUT_DIR/${tag}_raw.csv"

# Summarize
echo "==> Generating summary"
python scripts/summarize_ncu.py "$OUT_DIR/$tag.csv" "$OUT_DIR/$tag.summary.md" \
    --raw "$OUT_DIR/${tag}_raw.csv"

echo "==> Done: $OUT_DIR/$tag.summary.md"
