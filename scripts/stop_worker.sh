#!/bin/bash
set -euo pipefail

SSH_OPTS="-o BatchMode=yes -o ConnectTimeout=15"
RROOT=/shared/home/dyb587/mamba-opt

# Create STOP file — worker checks this each loop iteration
ssh $SSH_OPTS hu "touch $RROOT/worker/STOP && echo 'STOP file created'"
echo "Worker will exit after finishing current job (or within 5s if idle)"
