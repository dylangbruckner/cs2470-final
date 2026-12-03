#!/bin/bash
set -euo pipefail

# Profiling script per PLAN.md §11
# Usage: profile.sh <impl> <shape> <tag>
#
# Two-step approach (ADR-014):
#   Step 1: Run profile_driver.py WITHOUT ncu to complete autotuning and
#           emit the selected config to a JSON file.
#   Step 2: Run ncu with --pin-config so the kernel runs the EXACT config
#           bench uses, without any autotuning under ncu.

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

CONFIG_JSON="$OUT_DIR/${tag}_config.json"
LOG="$OUT_DIR/${tag}_driver.log"

echo "==> Profiling impl=$impl shape=$shape tag=$tag -> $OUT_DIR"

# --- Step 1: Autotune without ncu, emit config ---
echo "==> Step 1: autotuning without ncu"
python scripts/profile_driver.py "$impl" "$shape" --emit-config "$CONFIG_JSON" 2>&1 | tee "$LOG.step1"

# Extract selected config from step 1 log
SELECTED_CONFIG=$(grep "^SELECTED_CONFIG:" "$LOG.step1" || echo "SELECTED_CONFIG: unknown")
KERNEL_REGS=$(grep "^KERNEL_REGS:" "$LOG.step1" || echo "KERNEL_REGS: unknown")
echo "==> $SELECTED_CONFIG"
echo "==> $KERNEL_REGS"

# --- Step 2: Profile with pinned config under ncu ---
if [[ "$impl" == "cuda" ]]; then
    # CUDA: no autotuning, single step
    echo "==> Step 2: ncu profiling (cuda, no pinning needed)"
    $NCU --set full --import-source yes \
        -k regex:selective_scan \
        --nvtx --nvtx-include "profile/" \
        --launch-count 1 \
        -f -o "$OUT_DIR/$tag" \
        python scripts/profile_driver.py "$impl" "$shape" 2>&1 | tee "$LOG"
else
    echo "==> Step 2: ncu profiling with pinned config"
    $NCU --set full --import-source yes \
        -k regex:selective_scan \
        --nvtx --nvtx-include "profile/" \
        --launch-count 1 \
        -f -o "$OUT_DIR/$tag" \
        python scripts/profile_driver.py "$impl" "$shape" --pin-config "$CONFIG_JSON" 2>&1 | tee "$LOG"
fi

# Export details page to CSV
echo "==> Exporting details CSV"
$NCU --import "$OUT_DIR/$tag.ncu-rep" --page details --csv > "$OUT_DIR/$tag.csv"

# Export raw page to CSV (for stall-reason breakdown)
echo "==> Exporting raw CSV"
$NCU --import "$OUT_DIR/$tag.ncu-rep" --page raw --csv > "$OUT_DIR/${tag}_raw.csv"

# Summarize — prepend selected config + regs to summary
echo "==> Generating summary"
python scripts/summarize_ncu.py "$OUT_DIR/$tag.csv" "$OUT_DIR/$tag.summary.md" \
    --raw "$OUT_DIR/${tag}_raw.csv" --shape "$shape"

{
    echo "**$SELECTED_CONFIG**"
    echo "**$KERNEL_REGS**"
    echo ""
    cat "$OUT_DIR/$tag.summary.md"
} > "$OUT_DIR/${tag}_summary_tmp.md"
mv "$OUT_DIR/${tag}_summary_tmp.md" "$OUT_DIR/$tag.summary.md"

echo "==> Done: $OUT_DIR/$tag.summary.md"
