#!/bin/bash
set -euo pipefail
# Profile B1_D2048_L512_N16 with both NB=4 and NB=16 configs, forced.

NCU=/usr/local/cuda-13.0/bin/ncu
OUT_DIR="${RUN_DIR:-.}/ncu"
mkdir -p "$OUT_DIR"
SHAPE=B1_D2048_L512_N16

# --- NB=4 / BLOCK_L=512 ---
TAG=v012_B1_NB4
cat > "$OUT_DIR/${TAG}_config.json" <<'EOF'
{"_selective_scan_fwd_v012":{"kwargs":{"BLOCK_L":512,"NB":4},"num_warps":1,"num_stages":1,"num_ctas":1,"maxnreg":null}}
EOF

echo "==> Profiling $TAG"
$NCU --set full --import-source yes \
    -k regex:selective_scan \
    --nvtx --nvtx-include "profile/" \
    --launch-count 1 \
    -f -o "$OUT_DIR/$TAG" \
    python scripts/profile_driver.py kernels/scan_v012.py "$SHAPE" --pin-config "$OUT_DIR/${TAG}_config.json" 2>&1 | tee "$OUT_DIR/${TAG}_driver.log"

$NCU --import "$OUT_DIR/$TAG.ncu-rep" --page details --csv > "$OUT_DIR/$TAG.csv"
$NCU --import "$OUT_DIR/$TAG.ncu-rep" --page raw --csv > "$OUT_DIR/${TAG}_raw.csv"
python scripts/summarize_ncu.py "$OUT_DIR/$TAG.csv" "$OUT_DIR/$TAG.summary.md" --raw "$OUT_DIR/${TAG}_raw.csv" --shape "$SHAPE"

# --- NB=16 / BLOCK_L=64 (v007 fallback) ---
TAG=v012_B1_NB16
cat > "$OUT_DIR/${TAG}_config.json" <<'EOF'
{"_selective_scan_fwd_v012":{"kwargs":{"BLOCK_L":64,"NB":16},"num_warps":1,"num_stages":1,"num_ctas":1,"maxnreg":null}}
EOF

echo "==> Profiling $TAG"
$NCU --set full --import-source yes \
    -k regex:selective_scan \
    --nvtx --nvtx-include "profile/" \
    --launch-count 1 \
    -f -o "$OUT_DIR/$TAG" \
    python scripts/profile_driver.py kernels/scan_v012.py "$SHAPE" --pin-config "$OUT_DIR/${TAG}_config.json" 2>&1 | tee "$OUT_DIR/${TAG}_driver.log"

$NCU --import "$OUT_DIR/$TAG.ncu-rep" --page details --csv > "$OUT_DIR/$TAG.csv"
$NCU --import "$OUT_DIR/$TAG.ncu-rep" --page raw --csv > "$OUT_DIR/${TAG}_raw.csv"
python scripts/summarize_ncu.py "$OUT_DIR/$TAG.csv" "$OUT_DIR/$TAG.summary.md" --raw "$OUT_DIR/${TAG}_raw.csv" --shape "$SHAPE"

echo "==> Done: both configs profiled"
