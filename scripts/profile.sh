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

mkdir -p ncu

echo "==> Profiling impl=$impl shape=$shape tag=$tag"

# Run ncu profiling
$NCU --set full --import-source yes \
    -k regex:selective_scan \
    --launch-skip 5 --launch-count 1 \
    -f -o "ncu/$tag" \
    python harness/bench.py --profile-only --impl "$impl" --shape "$shape"

# Export to CSV
echo "==> Exporting CSV"
$NCU --import "ncu/$tag.ncu-rep" --page details --csv > "ncu/$tag.csv"

# Summarize
echo "==> Generating summary"
python scripts/summarize_ncu.py "ncu/$tag.csv" "ncu/$tag.summary.md"

echo "==> Done: ncu/$tag.summary.md"
