#!/bin/bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SSH_OPTS="-o BatchMode=yes -o ConnectTimeout=15"
RROOT=/shared/home/dyb587/mamba-opt
ENV_FILE="$REPO_DIR/.env"

# Deploy cluster scripts first (before any sbatch that might use them)
rsync -az --timeout=30 -e "ssh $SSH_OPTS" "$REPO_DIR/cluster/" "hu:$RROOT/cluster.new/"
ssh $SSH_OPTS hu "
    cp $RROOT/cluster.new/worker.sh $RROOT/cluster/worker.sh.new
    mv -f $RROOT/cluster/worker.sh.new $RROOT/cluster/worker.sh
    cp $RROOT/cluster.new/worker.sbatch $RROOT/cluster/worker.sbatch
    rm -rf $RROOT/cluster.new
    chmod +x $RROOT/cluster/worker.sh $RROOT/cluster/worker.sbatch
    rm -f $RROOT/worker/STOP
"

# Ensure worker allocation exists
bash "$REPO_DIR/scripts/gpu_alloc.sh" || exit $?

JOBID=$(grep '^JOBID=' "$ENV_FILE" | cut -d= -f2)
state=$(ssh $SSH_OPTS hu "squeue -h -j $JOBID -o '%t'" 2>/dev/null || true)

if [ "$state" != "R" ]; then
    echo "Worker job $JOBID not running (state=$state). Wait for it to start."
    exit 2
fi

# Check heartbeat age — only intervene if stale (>120s) or missing
hb_epoch=$(ssh $SSH_OPTS hu "grep '^epoch=' $RROOT/worker/heartbeat 2>/dev/null | cut -d= -f2" 2>/dev/null || true)
now=$(date +%s)
if [ -n "$hb_epoch" ]; then
    age=$((now - hb_epoch))
    if [ "$age" -lt 120 ]; then
        echo "Worker heartbeat is fresh (${age}s old). Already running."
        exit 0
    fi
    echo "Worker heartbeat stale (${age}s old). Starting worker via srun --overlap."
else
    echo "No heartbeat. Starting worker."
fi

# Clear stale locks
ssh $SSH_OPTS hu "rm -f $RROOT/worker/worker.pid $RROOT/worker/worker.lock"

# Start worker via srun --overlap (for when sbatch step died but allocation lives)
ssh $SSH_OPTS hu "nohup srun --jobid=$JOBID --overlap bash $RROOT/cluster/worker.sh >> $RROOT/worker/worker.log 2>&1 &
echo \$!
disown"

echo "Worker started in job $JOBID"
