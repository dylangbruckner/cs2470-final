#!/bin/bash
set -euo pipefail
# Profile with a forced config (bypass autotuner).
# Usage: profile_forced.sh <impl> <shape> <tag> <config_json_literal>
# Example: profile_forced.sh kernels/scan_v012.py B1_D2048_L512_N16 v012_NB4 \
#   '{"_selective_scan_fwd_v012":{"kwargs":{"BLOCK_L":512,"NB":4},"num_warps":1,"num_stages":1,"num_ctas":1,"maxnreg":null}}'

if [[ $# -ne 4 ]]; then
    echo "Usage: $0 <impl> <shape> <tag> <config_json>" >&2
    exit 1
fi

impl="$1"
shape="$2"
tag="$3"
config_json="$4"

NCU=/usr/local/cuda-13.0/bin/ncu
OUT_DIR="${RUN_DIR:-.}/ncu"
mkdir -p "$OUT_DIR"

echo "$config_json" > "$OUT_DIR/${tag}_config.json"

echo "==> Forced profile: impl=$impl shape=$shape tag=$tag"
echo "==> Config: $config_json"

$NCU --set full --import-source yes \
    -k regex:selective_scan \
    --nvtx --nvtx-include "profile/" \
    --launch-count 1 \
    -f -o "$OUT_DIR/$tag" \
    python scripts/profile_driver.py "$impl" "$shape" --pin-config "$OUT_DIR/${tag}_config.json" 2>&1 | tee "$OUT_DIR/${tag}_driver.log"

echo "==> Exporting details CSV"
$NCU --import "$OUT_DIR/$tag.ncu-rep" --page details --csv > "$OUT_DIR/$tag.csv"

echo "==> Exporting raw CSV"
$NCU --import "$OUT_DIR/$tag.ncu-rep" --page raw --csv > "$OUT_DIR/${tag}_raw.csv"

echo "==> Generating summary"
python scripts/summarize_ncu.py "$OUT_DIR/$tag.csv" "$OUT_DIR/$tag.summary.md" \
    --raw "$OUT_DIR/${tag}_raw.csv" --shape "$shape"

echo "==> Done: $OUT_DIR/$tag.summary.md"
