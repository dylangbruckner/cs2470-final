#!/bin/bash
set -euo pipefail
# Profile CUDA selective_scan kernel and export details + raw CSVs.
# Usage: profile_cuda_ref.sh <tag> [--shape B8_D2048_L2048_N16]
# Runs inside $RUN_DIR (set by worker) or cwd.

NCU=/usr/local/cuda-13.0/bin/ncu
OUT_DIR="${RUN_DIR:-.}/ncu"
mkdir -p "$OUT_DIR"

tag="${1:?Usage: profile_cuda_ref.sh <tag>}"
shape="${2:-B8_D2048_L2048_N16}"

echo "==> CUDA profile: tag=$tag shape=$shape -> $OUT_DIR"

# Profile: bench.py --profile-only without --impl runs CUDA kernel
$NCU --set full --import-source yes \
    -k regex:selective_scan \
    --launch-skip 5 --launch-count 1 \
    -f -o "$OUT_DIR/$tag" \
    python harness/bench.py --profile-only

# Export details CSV
echo "==> Exporting details CSV"
$NCU --import "$OUT_DIR/$tag.ncu-rep" --page details --csv > "$OUT_DIR/$tag.csv"

# Export raw CSV
echo "==> Exporting raw CSV"
$NCU --import "$OUT_DIR/$tag.ncu-rep" --page raw --csv > "$OUT_DIR/${tag}_raw.csv"

# Summarize
echo "==> Generating summary"
python scripts/summarize_ncu.py "$OUT_DIR/$tag.csv" "$OUT_DIR/$tag.summary.md" \
    --raw "$OUT_DIR/${tag}_raw.csv" --shape "$shape"

echo "==> Done: $OUT_DIR/$tag.summary.md"
