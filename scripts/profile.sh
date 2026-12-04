#!/bin/bash
set -euo pipefail

# Profiling script per PLAN.md §11
# Usage: profile.sh <impl> <shape> <tag> [<pin-config.json>]
#
# Two-step approach (ADR-014):
#   Step 1: Run profile_driver.py WITHOUT ncu to complete autotuning and
#           emit the selected config to a JSON file.
#   Step 2: Run ncu with --pin-config so the kernel runs the EXACT config
#           bench uses, without any autotuning under ncu.
# Then: export CSVs, generate summary, extract SASS opcodes.
#
# Optional 4th arg: path to a pre-made config JSON. Skips step 1 entirely.

if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "Usage: $0 <impl> <shape> <tag> [<pin-config.json>]" >&2
    exit 1
fi

impl="$1"
shape="$2"
tag="$3"
PIN_CONFIG="${4:-}"

NCU=/usr/local/cuda-13.0/bin/ncu
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"

# Output goes to $RUN_DIR/ncu/ (set by caller), falling back to ./ncu/
OUT_DIR="${RUN_DIR:-.}/ncu"
mkdir -p "$OUT_DIR"

CONFIG_JSON="$OUT_DIR/${tag}_config.json"
LOG="$OUT_DIR/${tag}_driver.log"

echo "==> Profiling impl=$impl shape=$shape tag=$tag -> $OUT_DIR"

# --- Step 1: Autotune without ncu, emit config ---
if [[ -n "$PIN_CONFIG" ]]; then
    echo "==> Step 1: SKIPPED (using provided config: $PIN_CONFIG)"
    cp "$PIN_CONFIG" "$CONFIG_JSON"
    # Run one warmup with pinned config to get SELECTED_CONFIG and KERNEL_REGS
    python scripts/profile_driver.py "$impl" "$shape" --pin-config "$CONFIG_JSON" 2>&1 | tee "$LOG.step1"
else
    echo "==> Step 1: autotuning without ncu"
    python scripts/profile_driver.py "$impl" "$shape" --emit-config "$CONFIG_JSON" 2>&1 | tee "$LOG.step1"
fi

# Extract selected config from step 1 log
SELECTED_CONFIG=$(grep "^SELECTED_CONFIG:" "$LOG.step1" || echo "SELECTED_CONFIG: unknown")
KERNEL_REGS=$(grep "^KERNEL_REGS:" "$LOG.step1" || echo "KERNEL_REGS: unknown")
echo "==> $SELECTED_CONFIG"
echo "==> $KERNEL_REGS"

# --- Step 2: Profile with pinned config under ncu ---
if [[ "$impl" == "cuda" ]]; then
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

# Export source page to CSV (for per-opcode SASS counts)
echo "==> Exporting source CSV"
$NCU --import "$OUT_DIR/$tag.ncu-rep" --page source --csv > "$OUT_DIR/${tag}_source.csv" 2>/dev/null || true

# Summarize
echo "==> Generating summary"
python scripts/summarize_ncu.py "$OUT_DIR/$tag.csv" "$OUT_DIR/$tag.summary.md" \
    --raw "$OUT_DIR/${tag}_raw.csv" --shape "$shape"

# Build SASS opcode table and append to summary
if [[ -s "$OUT_DIR/${tag}_source.csv" ]]; then
    echo "==> Generating SASS opcode table"
    SASS_ARGS="--source $OUT_DIR/${tag}_source.csv --shape $shape"

    # Add CUDA reference columns if available (from known profile runs)
    CUDA_N16_SRC="$REPO_DIR/results/runs/20261203-191208-check-sass-source/sass/cuda_B8N16_source.csv"
    CUDA_N128_SRC="$REPO_DIR/results/runs/20261203-191208-check-sass-source/sass/cuda_B8N128_source.csv"
    case "$shape" in
        *_N16)
            if [[ -f "$CUDA_N16_SRC" ]]; then
                # Derive CUDA ref shape: same B/D/L, N=16
                SASS_ARGS="$SASS_ARGS --ref $CUDA_N16_SRC --ref-shape B8_D2048_L2048_N16 --ref-label cuda_N16"
            fi
            ;;
        *_N128)
            if [[ -f "$CUDA_N128_SRC" ]]; then
                SASS_ARGS="$SASS_ARGS --ref $CUDA_N128_SRC --ref-shape B8_D2048_L2048_N128 --ref-label cuda_N128"
            fi
            ;;
    esac

    python scripts/sass_opcodes.py $SASS_ARGS --output "$OUT_DIR/${tag}_sass.md" 2>/dev/null || true

    if [[ -s "$OUT_DIR/${tag}_sass.md" ]]; then
        echo "" >> "$OUT_DIR/$tag.summary.md"
        cat "$OUT_DIR/${tag}_sass.md" >> "$OUT_DIR/$tag.summary.md"
    fi
fi

# Prepend selected config + regs to summary
{
    echo "**$SELECTED_CONFIG**"
    echo "**$KERNEL_REGS**"
    echo ""
    cat "$OUT_DIR/$tag.summary.md"
} > "$OUT_DIR/${tag}_summary_tmp.md"
mv "$OUT_DIR/${tag}_summary_tmp.md" "$OUT_DIR/$tag.summary.md"

echo "==> Done: $OUT_DIR/$tag.summary.md"
