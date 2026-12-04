#!/bin/bash
set -euo pipefail
# Profile with per-SASS-opcode instruction counts.
# Usage: profile_sass.sh <impl> <shape> <tag>
# Uses --set full plus per-opcode metrics.

if [[ $# -ne 3 ]]; then
    echo "Usage: $0 <impl> <shape> <tag>" >&2
    exit 1
fi

impl="$1"
shape="$2"
tag="$3"

NCU=/usr/local/cuda-13.0/bin/ncu
OUT_DIR="${RUN_DIR:-.}/ncu"
mkdir -p "$OUT_DIR"

CONFIG_JSON="$OUT_DIR/${tag}_config.json"

echo "==> SASS profile: impl=$impl shape=$shape tag=$tag"

if [[ "$impl" == "cuda" ]]; then
    # CUDA: no config pinning
    $NCU --set full --import-source yes \
        -k regex:selective_scan \
        --nvtx --nvtx-include "profile/" \
        --launch-count 1 \
        --metrics "regex:smsp__sass_inst_executed_op_.*\.sum" \
        -f -o "$OUT_DIR/$tag" \
        python scripts/profile_driver.py cuda "$shape" 2>&1 | tee "$OUT_DIR/${tag}_driver.log"
else
    # Step 1: autotune without ncu
    python scripts/profile_driver.py "$impl" "$shape" --emit-config "$CONFIG_JSON" 2>&1 | tee "$OUT_DIR/${tag}_driver.log.step1"
    # Step 2: pinned profile with SASS metrics
    $NCU --set full --import-source yes \
        -k regex:selective_scan \
        --nvtx --nvtx-include "profile/" \
        --launch-count 1 \
        --metrics "regex:smsp__sass_inst_executed_op_.*\.sum" \
        -f -o "$OUT_DIR/$tag" \
        python scripts/profile_driver.py "$impl" "$shape" --pin-config "$CONFIG_JSON" 2>&1 | tee "$OUT_DIR/${tag}_driver.log"
fi

# Export raw CSV (includes SASS opcodes)
$NCU --import "$OUT_DIR/$tag.ncu-rep" --page raw --csv > "$OUT_DIR/${tag}_raw.csv"

echo "==> Done: $OUT_DIR/${tag}_raw.csv"
