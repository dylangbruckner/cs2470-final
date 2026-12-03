#!/bin/bash
set -euo pipefail

# agent_loop.sh N [--dry-run]
# Runs N iterations of the optimization loop.
# Each iteration: preflight -> agent -> referee (G6) -> checkpoint.

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

MAX_ITERS="${1:-5}"
DRY_RUN=false
if [[ "${2:-}" == "--dry-run" ]] || [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=true
    if [[ "${1:-}" == "--dry-run" ]]; then
        MAX_ITERS=1
    fi
fi

LOG_DIR="$REPO_DIR/results/agent_logs"
mkdir -p "$LOG_DIR"
LOGFILE="$LOG_DIR/loop_$(date +%Y%m%d-%H%M%S).log"

SSH_OPTS="-o BatchMode=yes -o ConnectTimeout=15"

# Backoff state for agent failures
AGENT_FAILURES=0
MAX_AGENT_FAILURES=6
AGENT_BACKOFF=1800  # 30 min

log() {
    local msg="[$(date -Iseconds)] $*"
    echo "$msg" | tee -a "$LOGFILE"
}

check_reachable() {
    ssh $SSH_OPTS hu true &>/dev/null
}

wait_reachable() {
    local max_wait=28800  # 8 hours
    local start=$(date +%s)
    local notified=false

    while ! check_reachable; do
        local elapsed=$(( $(date +%s) - start ))
        if (( elapsed > max_wait )); then
            log "ERROR: cluster unreachable for ${max_wait}s, giving up"
            return 1
        fi
        if (( elapsed > 900 )) && ! $notified; then
            notify-send "Mamba loop: cluster unreachable for 15+ min — check VPN" 2>/dev/null || true
            notified=true
        fi
        log "SSH unreachable, retrying in 120s... (${elapsed}s elapsed)"
        sleep 120
    done
    return 0
}

get_worker_state() {
    # Returns: R, PD, CF, or empty
    local state
    state=$(ssh $SSH_OPTS hu "squeue -h -u dyb587 -n mamba-worker -o '%t'" 2>/dev/null | head -1 || true)
    echo "$state"
}

wait_worker_running() {
    log "Waiting for worker to reach state R..."
    while true; do
        if ! check_reachable; then
            wait_reachable || return 1
        fi
        local state
        state=$(get_worker_state)
        case "$state" in
            R)
                log "Worker is RUNNING"
                return 0
                ;;
            PD|CF)
                log "Worker state: $state — waiting 5 min"
                sleep 300
                ;;
            "")
                log "No worker found, running gpu_alloc.sh"
                bash "$REPO_DIR/scripts/gpu_alloc.sh" || {
                    local rc=$?
                    if (( rc == 75 )); then
                        wait_reachable || return 1
                        continue
                    fi
                    return $rc
                }
                sleep 30
                ;;
            *)
                log "Worker state: $state — unexpected, waiting 60s"
                sleep 60
                ;;
        esac
    done
}

get_current_gpu_model() {
    local hb
    hb=$(ssh $SSH_OPTS hu "cat /shared/home/dyb587/mamba-opt/worker/heartbeat 2>/dev/null" || true)
    echo "$hb" | grep '^gpu_model=' | cut -d= -f2
}

run_referee() {
    local gpu_model="$1"
    local model_key="${gpu_model// /_}"

    log "REFEREE G6: running check --best for $gpu_model"
    local check_id
    check_id=$(./scripts/remote.sh submit --kind check --exp referee -- "PYTHONPATH=. python -u harness/check.py --best" 2>&1 | tail -1) || {
        local rc=$?
        log "REFEREE: check submit failed (rc=$rc)"
        return $rc
    }
    log "REFEREE check run: $check_id"
    ./scripts/remote.sh wait "$check_id" || {
        local rc=$?
        log "REFEREE: check failed (rc=$rc, run=$check_id)"
        return $rc
    }

    log "REFEREE G6: running bench --best for $gpu_model"
    local bench_id
    bench_id=$(./scripts/remote.sh submit --kind bench --exp referee -- "PYTHONPATH=. python -u harness/bench.py --best --kind bench --exp referee" 2>&1 | tail -1) || {
        local rc=$?
        log "REFEREE: bench submit failed (rc=$rc)"
        return $rc
    }
    log "REFEREE bench run: $bench_id"
    ./scripts/remote.sh wait "$bench_id" || {
        local rc=$?
        log "REFEREE: bench failed (rc=$rc, run=$bench_id)"
        return $rc
    }

    log "REFEREE G6: PASSED"
    return 0
}

revert_kernels() {
    log "REVERTING kernels/ due to referee failure"
    git checkout -- kernels/ 2>/dev/null || true
    git clean -fdq kernels/ 2>/dev/null || true
}

# --- Main loop ---

log "=== agent_loop.sh starting: $MAX_ITERS iterations, dry_run=$DRY_RUN ==="

for (( i=1; i<=MAX_ITERS; i++ )); do
    log "--- Iteration $i/$MAX_ITERS ---"

    # 1. Preflight: reachability
    if ! wait_reachable; then
        log "ABORT: cluster unreachable beyond retry budget"
        break
    fi

    # 2. Ensure worker is running
    bash "$REPO_DIR/scripts/gpu_alloc.sh" 2>&1 | tee -a "$LOGFILE" || {
        rc=$?
        if (( rc == 75 )); then
            log "gpu_alloc unreachable, entering wait"
            wait_reachable || break
            bash "$REPO_DIR/scripts/gpu_alloc.sh" 2>&1 | tee -a "$LOGFILE" || true
        fi
    }

    # Wait for worker to be R before spending agent usage
    wait_worker_running || {
        log "Worker never reached R, skipping iteration"
        continue
    }

    gpu_model=$(get_current_gpu_model)
    log "GPU model: $gpu_model"

    if $DRY_RUN; then
        log "DRY RUN: preflight passed, skipping agent call"
        # Still run referee in dry-run
        log "DRY RUN: running referee only"
        if [ -f "$REPO_DIR/results/leaderboard.csv" ]; then
            run_referee "$gpu_model" && log "DRY RUN: referee passed" || log "DRY RUN: referee would fail (or no leaderboard entry)"
        else
            log "DRY RUN: no leaderboard.csv, skipping referee"
        fi
        ./scripts/checkpoint.sh "dry-run iter $i" 2>&1 | tee -a "$LOGFILE" || true
        log "DRY RUN: iteration $i complete"
        continue
    fi

    # 3. Run agent
    local_ts=$(date +%Y%m%d-%H%M%S)
    agent_log="$LOG_DIR/iter_${local_ts}.json"

    log "Starting agent iteration $i (log: $agent_log)"

    # Unset CLAUDECODE to avoid nested-session refusal
    unset CLAUDECODE 2>/dev/null || true
    unset CLAUDE_CODE_SESSION 2>/dev/null || true

    agent_rc=0
    claude -p "$(cat "$REPO_DIR/prompts/iterate.md")" \
        --max-turns 80 \
        --output-format json \
        --permission-mode acceptEdits \
        > "$agent_log" 2>&1 || agent_rc=$?

    if (( agent_rc != 0 )); then
        # Exit 75 from agent itself means nothing failed
        if (( agent_rc == 75 )); then
            log "Agent exited 75 (unreachable). Waiting for connectivity."
            wait_reachable || break
        else
            AGENT_FAILURES=$((AGENT_FAILURES + 1))
            log "Agent failed (rc=$agent_rc), failure $AGENT_FAILURES/$MAX_AGENT_FAILURES"
            if (( AGENT_FAILURES >= MAX_AGENT_FAILURES )); then
                log "ABORT: too many agent failures"
                break
            fi
            log "Backing off ${AGENT_BACKOFF}s"
            sleep "$AGENT_BACKOFF"
        fi
        # Checkpoint even on failure
        ./scripts/checkpoint.sh "loop iter $i: agent failed (rc=$agent_rc)" 2>&1 | tee -a "$LOGFILE" || true
        continue
    fi

    # Agent succeeded, reset failure counter
    AGENT_FAILURES=0

    # 4. Referee (G6)
    # Re-check reachability and worker state
    if ! wait_reachable; then
        log "Cluster unreachable before referee, checkpointing"
        ./scripts/checkpoint.sh "loop iter $i: unreachable before referee" 2>&1 | tee -a "$LOGFILE" || true
        continue
    fi

    # Verify GPU model hasn't changed
    new_gpu=$(get_current_gpu_model)
    if [[ "$new_gpu" != "$gpu_model" ]]; then
        log "WARNING: GPU model changed ($gpu_model -> $new_gpu). Waiting for original model."
        # For now, skip referee rather than block indefinitely
        log "Skipping referee for this iteration (model mismatch)"
        ./scripts/checkpoint.sh "loop iter $i: model mismatch, referee skipped" 2>&1 | tee -a "$LOGFILE" || true
        continue
    fi

    if [ -f "$REPO_DIR/results/leaderboard.csv" ]; then
        referee_rc=0
        run_referee "$gpu_model" || referee_rc=$?

        if (( referee_rc == 75 )); then
            log "Referee unreachable (exit 75). No revert."
            ./scripts/checkpoint.sh "loop iter $i: referee unreachable" 2>&1 | tee -a "$LOGFILE" || true
            continue
        elif (( referee_rc != 0 )); then
            log "REFEREE FAILED (rc=$referee_rc). Reverting kernels/."
            revert_kernels

            # Mark experiment as reverted in experiments.jsonl
            # (The last experiment should be the one just completed)
            python3 -c "
import json, sys
lines = open('results/experiments.jsonl').readlines()
if lines:
    entries = [json.loads(l) for l in lines]
    if entries[-1].get('status') == 'complete' and entries[-1].get('verdict') == 'accepted':
        entries[-1]['verdict'] = 'reverted'
        with open('results/experiments.jsonl', 'w') as f:
            for e in entries:
                f.write(json.dumps(e) + '\n')
        print(f\"Marked {entries[-1]['exp_id']} as reverted\")
" 2>&1 | tee -a "$LOGFILE" || true

            ./scripts/checkpoint.sh "loop iter $i: referee FAILED, reverted" 2>&1 | tee -a "$LOGFILE" || true
            continue
        fi
    else
        log "No leaderboard.csv yet, skipping referee"
    fi

    # 5. Checkpoint
    # Extract exp_id and verdict from the last experiments.jsonl entry
    exp_summary=$(python3 -c "
import json
lines = open('results/experiments.jsonl').readlines()
if lines:
    e = json.loads(lines[-1])
    print(f\"{e.get('exp_id','?')}: {e.get('verdict','?')}\")
else:
    print('no experiments')
" 2>/dev/null || echo "unknown")

    ./scripts/checkpoint.sh "loop iter $i: $exp_summary" 2>&1 | tee -a "$LOGFILE" || true
    log "Iteration $i complete: $exp_summary"
done

log "=== agent_loop.sh finished ($MAX_ITERS iterations) ==="
