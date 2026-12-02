#!/bin/bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RROOT=/shared/home/dyb587/mamba-opt
SSH_OPTS="-o BatchMode=yes -o ConnectTimeout=15"

if ! ssh $SSH_OPTS hu true &>/dev/null; then
    echo "Cluster unreachable"
    exit 75
fi

mkdir -p "$REPO_DIR/results/runs"

rc=0
rsync -az --timeout=30 -e "ssh $SSH_OPTS" \
    hu:"$RROOT/runs/" "$REPO_DIR/results/runs/" 2>/dev/null || rc=$?

case $rc in
    0) echo "Results pulled to results/runs/";;
    12|30|35|255) echo "rsync connection failed"; exit 75;;
    *) exit $rc;;
esac
