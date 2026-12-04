#!/bin/bash
set -euo pipefail

# loop_keeper.sh — restarts agent_loop.sh if it exits, until results/STOP_LOOP exists.
# Checks every 300s. Never kills anything.

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

KEEPER_LOG="$REPO_DIR/results/agent_logs/keeper.log"
mkdir -p "$(dirname "$KEEPER_LOG")"

log() {
    echo "[$(date -Iseconds)] $*" >> "$KEEPER_LOG"
}

log "loop_keeper.sh started (pid=$$)"

while true; do
    if [ -f "$REPO_DIR/results/STOP_LOOP" ]; then
        log "STOP_LOOP found, exiting"
        exit 0
    fi

    if [ ! -f "$REPO_DIR/results/PAUSE" ] && ! pgrep -f "^/bin/bash ./scripts/agent_loop.sh" >/dev/null 2>&1; then
        log "No agent_loop.sh running, starting one"
        nohup bash ./scripts/agent_loop.sh 12 >> results/agent_logs/nohup.out 2>&1 &
        log "Started agent_loop.sh (pid=$!)"
    fi

    sleep 300
done
