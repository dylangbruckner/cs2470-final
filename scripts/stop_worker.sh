#!/bin/bash
set -euo pipefail

SSH_OPTS="-o BatchMode=yes -o ConnectTimeout=15"
RROOT=/shared/home/dyb587/mamba-opt

# Create STOP file
ssh $SSH_OPTS hu "touch $RROOT/worker/STOP && echo 'STOP file created'"

# Cancel any PENDING mamba-worker successors
pending=$(ssh $SSH_OPTS hu "squeue -h -u dyb587 -n mamba-worker -t PD -o '%i'" 2>/dev/null || true)
if [ -n "$pending" ]; then
    for jid in $pending; do
        echo "Cancelling pending successor $jid"
        ssh $SSH_OPTS hu "scancel $jid" 2>/dev/null || true
    done
fi

echo "Worker will exit after finishing current job (or within 5s if idle)."
echo "STOP file remains until worker exits. start_worker.sh clears it."
