#!/bin/bash
set -euo pipefail

# agent_loop.sh N [--dry-run]
# Runs N iterations of the optimization loop.
# Each iteration: preflight -> agent -> referee (G6, only if accepted) -> checkpoint.

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

RROOT=/shared/home/dyb587/mamba-opt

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
LOGFILE="$LOG_DIR/loop_$(date +%Y%m%d-%H%M).log"

SSH_OPTS="-o BatchMode=yes -o ConnectTimeout=15"

# Backoff state for agent failures
AGENT_FAILURES=0
MAX_AGENT_FAILURES=6
AGENT_BACKOFF=1800  # 30 min

log() {
    local msg="[$(date -Iseconds)] $*"
    echo "$msg" | tee -a "$LOGFILE"
}

touch_loop_alive() {
    ssh $SSH_OPTS hu "touch $RROOT/worker/loop_alive" &>/dev/null || true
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
            notify-send "Mamba loop: cluster unreachable for 15+ min -- check VPN" 2>/dev/null || true
            notified=true
        fi
        log "SSH unreachable, retrying in 120s... (${elapsed}s elapsed)"
        sleep 120
    done
    return 0
}

get_worker_state() {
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
        touch_loop_alive
        local state
        state=$(get_worker_state)
        case "$state" in
            R)
                log "Worker is RUNNING"
                return 0
                ;;
            PD|CF)
                log "Worker state: $state -- waiting 5 min"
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
                log "Worker state: $state -- unexpected, waiting 60s"
                sleep 60
                ;;
        esac
    done
}

get_current_gpu_model() {
    local hb
    hb=$(ssh $SSH_OPTS hu "cat $RROOT/worker/heartbeat 2>/dev/null" || true)
    echo "$hb" | grep '^gpu_model=' | cut -d= -f2
}

# Save leaderboard row for a gpu model (for rollback on referee failure)
save_leaderboard_row() {
    local gpu_model="$1"
    SAVED_LEADERBOARD_ROW=""
    if [ -f "$REPO_DIR/results/leaderboard.csv" ]; then
        SAVED_LEADERBOARD_ROW=$(grep "$gpu_model" "$REPO_DIR/results/leaderboard.csv" || true)
    fi
}

# Restore leaderboard row on referee failure
restore_leaderboard_row() {
    local gpu_model="$1"
    if [ -z "$SAVED_LEADERBOARD_ROW" ]; then
        log "No saved leaderboard row to restore"
        return
    fi
    if [ ! -f "$REPO_DIR/results/leaderboard.csv" ]; then
        log "No leaderboard.csv to restore into"
        return
    fi
    # Remove current gpu_model rows and re-add saved row
    local tmp="$REPO_DIR/results/leaderboard.csv.tmp"
    head -1 "$REPO_DIR/results/leaderboard.csv" > "$tmp"  # header
    grep -v "$gpu_model" "$REPO_DIR/results/leaderboard.csv" | tail -n +2 >> "$tmp" || true
    echo "$SAVED_LEADERBOARD_ROW" >> "$tmp"
    mv -f "$tmp" "$REPO_DIR/results/leaderboard.csv"
    log "Restored leaderboard row for $gpu_model"
}

# Check if last experiment was accepted (new best)
last_experiment_accepted() {
    python3 -c "
import json
lines = open('results/experiments.jsonl').readlines()
if lines:
    e = json.loads(lines[-1])
    exit(0 if e.get('verdict') == 'accepted' else 1)
else:
    exit(1)
" 2>/dev/null
}

run_referee() {
    local gpu_model="$1"

    log "REFEREE G6: running check --best for $gpu_model"
    local check_id
    check_id=$(./scripts/remote.sh submit --kind check --exp referee -- "python -u harness/check.py --best" 2>&1 | tail -1) || {
        local rc=$?
        log "REFEREE: check submit failed (rc=$rc)"
        return $rc
    }
    log "REFEREE check run: $check_id"
    ./scripts/remote.sh wait "$check_id" || {
        local rc=$?
        log "REFEREE: check failed (rc=$rc, run=$check_id)"
        REFEREE_RUN_ID="$check_id"
        return $rc
    }

    log "REFEREE G6: running bench --best for $gpu_model"
    local bench_id
    bench_id=$(./scripts/remote.sh submit --kind bench --exp referee -- "python -u harness/bench.py --best --kind bench --exp referee" 2>&1 | tail -1) || {
        local rc=$?
        log "REFEREE: bench submit failed (rc=$rc)"
        return $rc
    }
    log "REFEREE bench run: $bench_id"
    ./scripts/remote.sh wait "$bench_id" || {
        local rc=$?
        log "REFEREE: bench failed (rc=$rc, run=$bench_id)"
        REFEREE_RUN_ID="$bench_id"
        return $rc
    }

    log "REFEREE G6: PASSED"
    return 0
}

# --- Main loop ---

SAVED_LEADERBOARD_ROW=""
REFEREE_RUN_ID=""

# Background: touch loop_alive every 10 min
(
    while true; do
        sleep 600
        kill -0 $$ 2>/dev/null || exit 0
        touch_loop_alive
    done
) &
ALIVE_PID=$!
trap "kill $ALIVE_PID 2>/dev/null; wait $ALIVE_PID 2>/dev/null || true" EXIT

log "=== agent_loop.sh starting: $MAX_ITERS iterations, dry_run=$DRY_RUN ==="

for (( i=1; i<=MAX_ITERS; i++ )); do
    log "--- Iteration $i/$MAX_ITERS ---"

    # 1. Preflight: reachability + touch loop_alive
    if ! wait_reachable; then
        log "ABORT: cluster unreachable beyond retry budget"
        break
    fi
    touch_loop_alive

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
        # Still run referee in dry-run if leaderboard has accepted best
        log "DRY RUN: running referee only"
        if [ -f "$REPO_DIR/results/leaderboard.csv" ] && last_experiment_accepted; then
            save_leaderboard_row "$gpu_model"
            run_referee "$gpu_model" && log "DRY RUN: referee passed" || log "DRY RUN: referee would fail (or no leaderboard entry)"
        else
            log "DRY RUN: no accepted best, skipping referee"
        fi
        ./scripts/checkpoint.sh "dry-run iter $i" 2>&1 | tee -a "$LOGFILE" || true
        log "DRY RUN: iteration $i complete"
        continue
    fi

    # Save leaderboard state before agent runs
    save_leaderboard_row "$gpu_model"

    # 3. Run agent (timeout 3h, stream-json for live log, max-turns 150)
    local_ts=$(date +%Y%m%d-%H%M%S)
    agent_log="$LOG_DIR/iter_${local_ts}.json"

    log "Starting agent iteration $i (log: $agent_log)"

    # Unset CLAUDECODE to avoid nested-session refusal
    unset CLAUDECODE 2>/dev/null || true
    unset CLAUDE_CODE_SESSION 2>/dev/null || true

    agent_rc=0
    timeout 3h claude -p "$(cat "$REPO_DIR/prompts/iterate.md")" \
        --max-turns 150 \
        --output-format stream-json \
        --verbose \
        --permission-mode acceptEdits \
        > "$agent_log" 2>&1 || agent_rc=$?

    if (( agent_rc != 0 )); then
        if (( agent_rc == 75 )); then
            # Unreachable — nothing failed
            log "Agent exited 75 (unreachable). Waiting for connectivity."
            wait_reachable || break
        elif (( agent_rc == 124 )); then
            # 3h timeout or max-turns — no backoff, next iteration resumes from STATE.md
            log "Agent hit time/turn limit (rc=124). No backoff, continuing."
        elif grep -qi "usage.limit\|rate.limit\|token.limit\|billing\|quota" "$agent_log" 2>/dev/null; then
            # Usage limit — extract reset time or default 30 min
            local reset_seconds=1800
            local reset_match
            reset_match=$(grep -oP '\d+\s*(minutes?|seconds?|hours?)' "$agent_log" 2>/dev/null | tail -1 || true)
            if [ -n "$reset_match" ]; then
                log "Usage limit hit. Reset hint: $reset_match. Sleeping ${reset_seconds}s."
            else
                log "Usage limit hit. Sleeping ${reset_seconds}s."
            fi
            sleep "$reset_seconds"
        else
            # Other error — existing backoff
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

    # 4. Referee (G6) — only if iteration produced a new accepted best
    if ! last_experiment_accepted; then
        log "Last experiment not accepted, skipping referee"
    else
        # Re-check reachability and worker state
        if ! wait_reachable; then
            log "Cluster unreachable before referee, checkpointing"
            ./scripts/checkpoint.sh "loop iter $i: unreachable before referee" 2>&1 | tee -a "$LOGFILE" || true
            continue
        fi

        # Verify GPU model hasn't changed
        new_gpu=$(get_current_gpu_model)
        if [[ "$new_gpu" != "$gpu_model" ]]; then
            log "WARNING: GPU model changed ($gpu_model -> $new_gpu). Skipping referee."
            ./scripts/checkpoint.sh "loop iter $i: model mismatch, referee skipped" 2>&1 | tee -a "$LOGFILE" || true
            continue
        fi

        REFEREE_RUN_ID=""
        referee_rc=0
        run_referee "$gpu_model" || referee_rc=$?

        if (( referee_rc == 75 )); then
            log "Referee unreachable (exit 75). No revert."
            ./scripts/checkpoint.sh "loop iter $i: referee unreachable" 2>&1 | tee -a "$LOGFILE" || true
            continue
        elif (( referee_rc != 0 )); then
            log "REFEREE FAILED (rc=$referee_rc). Restoring leaderboard, marking reverted."
            restore_leaderboard_row "$gpu_model"

            # Mark experiment as reverted with referee run_id
            python3 -c "
import json
lines = open('results/experiments.jsonl').readlines()
if lines:
    entries = [json.loads(l) for l in lines]
    if entries[-1].get('verdict') == 'accepted':
        entries[-1]['verdict'] = 'reverted'
        entries[-1]['referee_run_id'] = '${REFEREE_RUN_ID}'
        with open('results/experiments.jsonl', 'w') as f:
            for e in entries:
                f.write(json.dumps(e) + '\n')
        print(f\"Marked {entries[-1]['exp_id']} as reverted (referee={entries[-1]['referee_run_id']})\")
" 2>&1 | tee -a "$LOGFILE" || true

            ./scripts/checkpoint.sh "loop iter $i: referee FAILED, reverted" 2>&1 | tee -a "$LOGFILE" || true
            continue
        fi
    fi

    # 5. Checkpoint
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
