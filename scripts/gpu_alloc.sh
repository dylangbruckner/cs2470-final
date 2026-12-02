#!/bin/bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RROOT=/shared/home/dyb587/mamba-opt
ENV_FILE="$REPO_DIR/.env"
SSH_OPTS="-o BatchMode=yes -o ConnectTimeout=15"

run_ssh() {
    local rc=0
    ssh $SSH_OPTS hu "$@" || rc=$?
    case $rc in
        0) return 0;;
        255) echo "Cluster unreachable"; exit 75;;
        *) return $rc;;
    esac
}

# Check reachability
if ! ssh $SSH_OPTS hu true &>/dev/null; then
    echo "Cluster unreachable (SSH failed)"
    exit 75
fi

# Read existing JOBID from .env
JOBID=""
if [ -f "$ENV_FILE" ]; then
    JOBID=$(grep '^JOBID=' "$ENV_FILE" 2>/dev/null | cut -d= -f2 || true)
fi

# Check if existing job is still alive
if [ -n "$JOBID" ]; then
    state=$(run_ssh "squeue -h -j $JOBID -o '%t' 2>/dev/null" 2>/dev/null || true)
    if [ -n "$state" ]; then
        echo "Worker job $JOBID: state=$state"
        if [ "$state" = "PD" ]; then
            reason=$(run_ssh "squeue -h -j $JOBID -o '%r'" 2>/dev/null || true)
            start_est=$(run_ssh "scontrol show job $JOBID 2>/dev/null | grep StartTime" 2>/dev/null || true)
            echo "  Reason: $reason"
            echo "  $start_est"
        fi
        exit 0
    fi
    JOBID=""
fi

# Check for any mamba-worker job
existing=$(run_ssh "squeue -h -u dyb587 -n mamba-worker -o '%i %t %r'" 2>/dev/null || true)
if [ -n "$existing" ]; then
    JOBID=$(echo "$existing" | awk '{print $1}' | head -1)
    state=$(echo "$existing" | awk '{print $2}' | head -1)
    echo "Found existing worker job $JOBID: state=$state"
    grep -v '^JOBID=' "$ENV_FILE" > "$ENV_FILE.tmp" 2>/dev/null || true
    echo "JOBID=$JOBID" >> "$ENV_FILE.tmp"
    mv -f "$ENV_FILE.tmp" "$ENV_FILE"
    exit 0
fi

# No worker, submit one
echo "No worker job found, submitting..."
run_ssh "mkdir -p $RROOT/cluster $RROOT/queue/pending $RROOT/queue/running $RROOT/queue/done $RROOT/worker $RROOT/runs" 2>/dev/null

JOBID=$(run_ssh "sbatch --parsable $RROOT/cluster/worker.sbatch" 2>&1)
if [ $? -ne 0 ] || [ -z "$JOBID" ]; then
    echo "sbatch failed: $JOBID"
    exit 1
fi

echo "Submitted worker job $JOBID"
grep -v '^JOBID=' "$ENV_FILE" > "$ENV_FILE.tmp" 2>/dev/null || true
echo "JOBID=$JOBID" >> "$ENV_FILE.tmp"
mv -f "$ENV_FILE.tmp" "$ENV_FILE"

state=$(run_ssh "squeue -h -j $JOBID -o '%t'" 2>/dev/null || true)
echo "Worker job $JOBID: state=$state"
if [ "$state" = "PD" ]; then
    reason=$(run_ssh "squeue -h -j $JOBID -o '%r'" 2>/dev/null || true)
    start_est=$(run_ssh "scontrol show job $JOBID 2>/dev/null | grep StartTime" 2>/dev/null || true)
    echo "  Reason: $reason"
    echo "  $start_est"
fi
