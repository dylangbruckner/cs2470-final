#!/bin/bash
set -euo pipefail

# Profiling script per PLAN.md §11
# Usage: profile.sh <impl> <shape> <tag>
#
# Uses profile_driver.py to complete autotuning BEFORE ncu captures,
# then profiles a single post-autotune call via NVTX range.
# See ADR-014 for the bug this fixes.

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

# Capture selected config (profile_driver.py prints it to stdout)
# ncu inherits stdout, so we tee to get the config line later.
LOG="$OUT_DIR/${tag}_driver.log"

$NCU --set full --import-source yes \
    -k regex:selective_scan \
    --nvtx --nvtx-include "profile/" \
    --launch-count 1 \
    -f -o "$OUT_DIR/$tag" \
    python scripts/profile_driver.py "$impl" "$shape" 2>&1 | tee "$LOG"

# Extract selected config from driver log
SELECTED_CONFIG=$(grep "^SELECTED_CONFIG:" "$LOG" || echo "SELECTED_CONFIG: unknown")
echo "==> $SELECTED_CONFIG"

# Export details page to CSV
echo "==> Exporting details CSV"
$NCU --import "$OUT_DIR/$tag.ncu-rep" --page details --csv > "$OUT_DIR/$tag.csv"

# Export raw page to CSV (for stall-reason breakdown)
echo "==> Exporting raw CSV"
$NCU --import "$OUT_DIR/$tag.ncu-rep" --page raw --csv > "$OUT_DIR/${tag}_raw.csv"

# Summarize — prepend selected config to summary
echo "==> Generating summary"
python scripts/summarize_ncu.py "$OUT_DIR/$tag.csv" "$OUT_DIR/$tag.summary.md" \
    --raw "$OUT_DIR/${tag}_raw.csv" --shape "$shape"

# Prepend selected config to summary
{
    echo "**$SELECTED_CONFIG**"
    echo ""
    cat "$OUT_DIR/$tag.summary.md"
} > "$OUT_DIR/${tag}_summary_tmp.md"
mv "$OUT_DIR/${tag}_summary_tmp.md" "$OUT_DIR/$tag.summary.md"

echo "==> Done: $OUT_DIR/$tag.summary.md"
