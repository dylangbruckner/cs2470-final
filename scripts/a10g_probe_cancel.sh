#!/bin/bash
# safe_cancel_probe — cancel a probe job ONLY if it passes all safety checks.
# Usage: bash a10g_probe_cancel.sh <probe_id> [probe_id2 ...]
# PROBE_IDS read from results/a10g_probe_ids.txt (one ID per line).
# WORKER_IDS derived live from squeue.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SSH_OPTS="-o BatchMode=yes -o ConnectTimeout=15"
PROBE_IDS_FILE="$REPO_DIR/results/a10g_probe_ids.txt"

safe_cancel_probe() {
    local id="$1"

    # 0. Validate id is numeric only
    if ! [[ "$id" =~ ^[0-9]+$ ]]; then
        echo "REFUSE: '$id' is not a valid numeric job ID"
        return 1
    fi

    # 1. Check id is in PROBE_IDS file
    if ! grep -qx "$id" "$PROBE_IDS_FILE" 2>/dev/null; then
        echo "REFUSE: $id not in $PROBE_IDS_FILE"
        return 1
    fi

    # 2. Re-derive WORKER_IDS from squeue right now
    local worker_ids
    worker_ids=$(ssh $SSH_OPTS hu "squeue -u \$USER -h -o '%i %j' | grep 'mamba-worker' | awk '{print \$1}'" 2>/dev/null) || {
        echo "REFUSE: cannot query squeue to derive WORKER_IDS"
        return 1
    }
    if [ -z "$worker_ids" ]; then
        echo "REFUSE: WORKER_IDS list is empty (cannot verify safety)"
        return 1
    fi

    # Check id is NOT a worker
    if echo "$worker_ids" | grep -qx "$id"; then
        echo "REFUSE: $id is a worker job!"
        return 1
    fi

    # 3. Verify job name is exactly "a10g-probe"
    local job_name
    job_name=$(ssh $SSH_OPTS hu "squeue -j $id -h -o '%j'" 2>/dev/null) || {
        echo "REFUSE: cannot query job name for $id (may have already finished)"
        return 1
    }
    job_name=$(echo "$job_name" | tr -d '[:space:]')
    if [ "$job_name" != "a10g-probe" ]; then
        echo "REFUSE: job $id has name '$job_name', expected 'a10g-probe'"
        return 1
    fi

    # Record worker states before cancel
    local before_states
    before_states=$(ssh $SSH_OPTS hu "squeue -u \$USER -h -o '%i %j %T'" 2>/dev/null)
    echo "Worker state BEFORE cancel:"
    echo "$before_states" | grep "mamba-worker" || true

    # 4. Cancel
    echo "Cancelling probe job $id..."
    ssh $SSH_OPTS hu "scancel $id"

    # 5. Verify workers still running
    sleep 2
    local after_states
    after_states=$(ssh $SSH_OPTS hu "squeue -u \$USER -h -o '%i %j %T'" 2>/dev/null)
    echo "Worker state AFTER cancel:"
    echo "$after_states" | grep "mamba-worker" || true

    # Verify each worker is still present
    local all_ok=true
    while IFS= read -r wid; do
        if ! echo "$after_states" | grep -q "^${wid} "; then
            echo "WARNING: worker $wid no longer in queue after cancel!"
            all_ok=false
        fi
    done <<< "$worker_ids"

    if $all_ok; then
        echo "All worker jobs confirmed still running."
    else
        echo "ALERT: Some worker jobs may have been affected!"
    fi
}

if [ $# -eq 0 ]; then
    echo "Usage: $0 <probe_job_id> [probe_job_id2 ...]"
    exit 1
fi

for pid in "$@"; do
    safe_cancel_probe "$pid"
done
