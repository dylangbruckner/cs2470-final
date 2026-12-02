#!/bin/bash
set -euo pipefail

# nsys profiling script
# Usage: nsys.sh <tag> [command args...]

SSH_OPTS="-o BatchMode=yes -o ConnectTimeout=15"

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <tag> [command args...]" >&2
    exit 1
fi

tag="$1"
shift

mkdir -p nsys

echo "==> nsys profile tag=$tag"
nsys profile -t cuda,nvtx --stats=true -o "nsys/$tag" "$@"
echo "==> Done: nsys/$tag"
