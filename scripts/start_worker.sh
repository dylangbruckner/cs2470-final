#!/bin/bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SSH_OPTS="-o BatchMode=yes -o ConnectTimeout=15"
RROOT=/shared/home/dyb587/mamba-opt
ENV_FILE="$REPO_DIR/.env"

bash "$REPO_DIR/scripts/gpu_alloc.sh" || exit $?

JOBID=$(grep '^JOBID=' "$ENV_FILE" | cut -d= -f2)
state=$(ssh $SSH_OPTS hu "squeue -h -j $JOBID -o '%t'" 2>/dev/null || true)

if [ "$state" != "R" ]; then
    echo "Worker job $JOBID not running (state=$state). Wait for it to start."
    exit 2
fi

# Check if a worker is already running (pidfile check)
existing_pid=$(ssh $SSH_OPTS hu "cat $RROOT/worker/worker.pid 2>/dev/null || true")
if [ -n "$existing_pid" ]; then
    alive=$(ssh $SSH_OPTS hu "srun --jobid=$JOBID --overlap kill -0 $existing_pid 2>/dev/null && echo yes || echo no" 2>/dev/null || echo no)
    if [ "$alive" = "yes" ]; then
        echo "Worker already running (pid $existing_pid). Not starting another."
        exit 0
    fi
    echo "Stale pidfile (pid $existing_pid not running), will start fresh"
fi

# Deploy cluster scripts
rsync -az --timeout=30 -e "ssh $SSH_OPTS" "$REPO_DIR/cluster/" "hu:$RROOT/cluster.new/"
ssh $SSH_OPTS hu "
    cp $RROOT/cluster.new/worker.sh $RROOT/cluster/worker.sh.new
    mv -f $RROOT/cluster/worker.sh.new $RROOT/cluster/worker.sh
    cp $RROOT/cluster.new/worker.sbatch $RROOT/cluster/worker.sbatch
    rm -rf $RROOT/cluster.new
    chmod +x $RROOT/cluster/worker.sh $RROOT/cluster/worker.sbatch
    rm -f $RROOT/worker/STOP
    rm -f $RROOT/worker/worker.pid
"

ssh $SSH_OPTS hu "nohup srun --jobid=$JOBID --overlap bash $RROOT/cluster/worker.sh >> $RROOT/worker/worker.log 2>&1 &
echo \$!
disown"

echo "Worker started in job $JOBID"
