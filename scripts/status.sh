#!/bin/bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RROOT=/shared/home/dyb587/mamba-opt
ENV_FILE="$REPO_DIR/.env"
SSH_OPTS="-o BatchMode=yes -o ConnectTimeout=15"

if ! ssh $SSH_OPTS hu true &>/dev/null; then
    echo "Cluster unreachable"
    exit 75
fi

run_ssh() { ssh $SSH_OPTS hu "$@"; }

echo "=== Worker Status ==="
JOBID=""
if [ -f "$ENV_FILE" ]; then
    JOBID=$(grep '^JOBID=' "$ENV_FILE" 2>/dev/null | cut -d= -f2 || true)
fi

if [ -n "$JOBID" ]; then
    state=$(run_ssh "squeue -h -j $JOBID -o '%i %t %r %N %S'" 2>/dev/null || true)
    if [ -n "$state" ]; then
        echo "Job: $state"
        job_state=$(echo "$state" | awk '{print $2}')
        if [ "$job_state" = "PD" ]; then
            start_est=$(run_ssh "scontrol show job $JOBID 2>/dev/null | grep StartTime" 2>/dev/null || true)
            echo "$start_est"
        fi
    else
        echo "Job $JOBID no longer exists"
    fi
else
    echo "No JOBID in .env"
fi

echo ""
echo "=== Heartbeat ==="
heartbeat=$(run_ssh "cat $RROOT/worker/heartbeat 2>/dev/null" 2>/dev/null || true)
if [ -n "$heartbeat" ]; then
    echo "$heartbeat"
    hb_epoch=$(echo "$heartbeat" | grep '^epoch=' | cut -d= -f2)
    now=$(date +%s)
    if [ -n "$hb_epoch" ]; then
        age=$((now - hb_epoch))
        echo "age=${age}s"
    fi
else
    echo "No heartbeat file"
fi

echo ""
echo "=== Queue ==="
pending=$(run_ssh "ls -1 $RROOT/queue/pending/*.job 2>/dev/null | wc -l" 2>/dev/null || echo 0)
running=$(run_ssh "ls -1 $RROOT/queue/running/*.job 2>/dev/null | wc -l" 2>/dev/null || echo 0)
done_count=$(run_ssh "ls -1 $RROOT/queue/done/*.job 2>/dev/null | wc -l" 2>/dev/null || echo 0)
echo "pending=$pending running=$running done=$done_count"

echo ""
echo "=== Recent Runs (last 10) ==="
run_ssh "ls -1dt $RROOT/runs/*/ 2>/dev/null | head -10 | while read d; do
    rid=\$(basename \"\$d\")
    status='no status'
    if [ -f \"\$d/status.json\" ]; then
        status=\$(python3 -c \"import json; d=json.load(open('\$d/status.json')); print(d.get('state','?'))\" 2>/dev/null || echo 'parse error')
    fi
    echo \"  \$rid  \$status\"
done" 2>/dev/null || echo "  No runs yet"
