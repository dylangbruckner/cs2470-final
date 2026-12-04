#!/bin/bash
set -euo pipefail
# Extract per-opcode SASS counts from .ncu-rep files and run sass_opcodes.py.
# Usage: extract_sass_opcodes.sh
# Expects to run from repo root with RUN_DIR set.

NCU=/usr/local/cuda-13.0/bin/ncu
OUT_DIR="${RUN_DIR:-.}/sass"
mkdir -p "$OUT_DIR"

# ncu-rep files from pinned profile runs
declare -A REPS
REPS[v012_B8D2048L2048N16]="../20261203-183229-profile-e012-pin/ncu/v012_B8D2048L2048N16.ncu-rep"
REPS[v012_B8D2048L2048N128]="../20261203-183421-profile-e012-pin/ncu/v012_B8D2048L2048N128.ncu-rep"
# CUDA profiles
REPS[cuda_B8D2048L2048N128]="../20261203-183611-profile-cuda-ref/ncu/cuda_B8D2048L2048N128.ncu-rep"

# Also need CUDA B8 N16 — use the original ref profile
REPS[cuda_B8D2048L2048N16]="../20261203-112427-profile-cuda-ref/ncu/cuda_ref.ncu-rep"

SHAPES=(B8_D2048_L2048_N16 B8_D2048_L2048_N128 B8_D2048_L2048_N128 B8_D2048_L2048_N16)
LABELS=(v012_B8D2048L2048N16 v012_B8D2048L2048N128 cuda_B8D2048L2048N128 cuda_B8D2048L2048N16)

# Export per-opcode metrics from each .ncu-rep
for label in "${LABELS[@]}"; do
    rep="${REPS[$label]}"
    echo "==> Exporting SASS opcodes: $label"
    # Resolve relative path from RUN_DIR
    rep_path="$(cd "$(dirname "$RUN_DIR/$rep")" && pwd)/$(basename "$rep")"
    if [ ! -f "$rep_path" ]; then
        echo "WARNING: $rep_path not found, skipping"
        continue
    fi
    # Export raw metrics including per-opcode SASS
    $NCU --import "$rep_path" \
        --metrics "regex:smsp__sass_inst_executed_op_.*\.sum" \
        --csv > "$OUT_DIR/${label}_sass.csv" 2>/dev/null || {
        echo "WARNING: per-opcode metrics not available for $label, trying page source"
        $NCU --import "$rep_path" --page source --csv > "$OUT_DIR/${label}_source.csv" 2>/dev/null || true
    }
done

# Run the Python analysis
echo "==> Running SASS opcode analysis"
ARGS=""
for i in "${!LABELS[@]}"; do
    label="${LABELS[$i]}"
    shape="${SHAPES[$i]}"
    csv="$OUT_DIR/${label}_sass.csv"
    if [ -f "$csv" ] && [ -s "$csv" ]; then
        ARGS="$ARGS $csv $shape"
    fi
done

if [ -n "$ARGS" ]; then
    python scripts/sass_opcodes.py $ARGS
else
    echo "No SASS opcode data available from ncu-rep files."
    echo "Per-opcode metrics (sass__inst_executed_op_*) require ncu --metrics collection."
    echo "Re-profile with: ncu --metrics regex:smsp__sass_inst_executed_op_.*\\.sum"
fi

echo "==> Done"
