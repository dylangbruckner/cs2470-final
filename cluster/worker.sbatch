#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 12:00:00
#SBATCH -J mamba-worker
#SBATCH -o /shared/home/dyb587/mamba-opt/worker/slurm-%j.out

# Hold the allocation. worker.sh is started via start_worker.sh.
RROOT=/shared/home/dyb587/mamba-opt
mkdir -p "$RROOT/worker" "$RROOT/queue/pending" "$RROOT/queue/running" "$RROOT/queue/done"
sleep infinity
