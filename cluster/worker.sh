#!/bin/bash
# Worker script: filesystem job queue consumer for Mamba optimization runs.
# Runs inside a Slurm allocation via srun --overlap.

set -u

RROOT=/shared/home/dyb587/mamba-opt
QUEUE="$RROOT/queue"
WORKER_DIR="$RROOT/worker"
HEARTBEAT="$WORKER_DIR/heartbeat"
LOG="$WORKER_DIR/worker.log"
MAX_ATTEMPTS=2
HEARTBEAT_INTERVAL=30
DEFAULT_TIMEOUT=7200

# Stop claiming when less than (longest timeout + 10 min) remains
CLAIM_CUTOFF=$((DEFAULT_TIMEOUT + 600))

# Submit successor 3 hours before time limit (queue waits are 1-2+ hours)
SUCCESSOR_LEAD_TIME=$((3 * 3600))

export PATH="/usr/local/cuda-13.0/bin:$PATH"

eval "$(conda shell.bash hook)" || true

mkdir -p "$QUEUE/pending" "$QUEUE/running" "$QUEUE/done" "$WORKER_DIR"

GPU_MODEL=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | xargs)
NODE=$(hostname)
SLURM_JOB="${SLURM_JOB_ID:-unknown}"
JOB_START=$(date +%s)
TIME_LIMIT=$((12 * 3600))

WORKER_STATE_FILE="$WORKER_DIR/state"
echo "idle" > "$WORKER_STATE_FILE"

SUCCESSOR_SUBMITTED=false
SUCCESSOR_ID=""
IDLE_SINCE=$JOB_START
IDLE_TIMEOUT=$((3 * 3600))  # Exit after 3h idle
STOP_FILE="$WORKER_DIR/STOP"

log() { echo "$(date -Iseconds) $*" >> "$LOG"; }
log "Worker starting: gpu=$GPU_MODEL node=$NODE job=$SLURM_JOB"

write_heartbeat() {
    local state
    state=$(cat "$WORKER_STATE_FILE" 2>/dev/null || echo "idle")
    local tmp="$HEARTBEAT.tmp.$$"
    cat > "$tmp" <<EOF
timestamp=$(date -Iseconds)
epoch=$(date +%s)
gpu_model=$GPU_MODEL
node=$NODE
slurm_job_id=$SLURM_JOB
state=$state
EOF
    mv -f "$tmp" "$HEARTBEAT"
}

recover_stale() {
    local job_file
    for job_file in "$QUEUE/running"/*.job; do
        [ -f "$job_file" ] || continue
        local base
        base=$(basename "$job_file")
        local attempt_file="$QUEUE/running/${base%.job}.attempts"
        local attempts=0
        [ -f "$attempt_file" ] && attempts=$(cat "$attempt_file")
        attempts=$((attempts + 1))

        if [ "$attempts" -ge "$MAX_ATTEMPTS" ]; then
            local run_id
            run_id=$(grep '^RUN_ID=' "$job_file" | cut -d= -f2 || true)
            if [ -n "$run_id" ] && [ -d "$RROOT/runs/$run_id" ]; then
                cat > "$RROOT/runs/$run_id/status.json" <<EOFJ
{"state": "INTERRUPTED", "exit_code": -1, "start": null, "end": "$(date -Iseconds)", "node": "$NODE", "slurm_job_id": "$SLURM_JOB", "attempt": $attempts}
EOFJ
            fi
            mv -f "$job_file" "$QUEUE/done/"
            rm -f "$attempt_file"
            log "Job $base interrupted after $attempts attempts"
        else
            echo "$attempts" > "$QUEUE/pending/${base%.job}.attempts"
            mv -f "$job_file" "$QUEUE/pending/"
            rm -f "$attempt_file"
            log "Job $base recovered (attempt $attempts)"
        fi
    done
}

time_remaining() {
    local now
    now=$(date +%s)
    echo $((TIME_LIMIT - (now - JOB_START)))
}

submit_successor() {
    if [ "$SUCCESSOR_SUBMITTED" = true ]; then
        return
    fi
    if command -v sbatch &>/dev/null; then
        local new_id
        new_id=$(sbatch --parsable "$RROOT/cluster/worker.sbatch" 2>/dev/null || true)
        if [ -n "$new_id" ]; then
            SUCCESSOR_SUBMITTED=true
            SUCCESSOR_ID="$new_id"
            log "Submitted successor worker: $new_id (lead time: $(time_remaining)s remaining)"
        else
            log "Could not submit successor from compute node"
        fi
    fi
}

check_successor_running() {
    # Check if successor has reached state R
    if [ -z "$SUCCESSOR_ID" ]; then return 1; fi
    local state
    state=$(squeue -h -j "$SUCCESSOR_ID" -o '%t' 2>/dev/null || true)
    [ "$state" = "R" ]
}

job_field() {
    local file="$1" key="$2" default="${3:-}"
    local val
    val=$(grep "^${key}=" "$file" 2>/dev/null | head -1 | cut -d= -f2- || true)
    echo "${val:-$default}"
}

# Main
recover_stale
write_heartbeat

# Background heartbeat updater
(
    while true; do
        sleep "$HEARTBEAT_INTERVAL"
        kill -0 $$ 2>/dev/null || exit 0
        write_heartbeat
    done
) &
HB_PID=$!
trap "kill $HB_PID 2>/dev/null; wait $HB_PID 2>/dev/null" EXIT

while true; do
    remaining=$(time_remaining)

    # Check STOP file
    if [ -f "$STOP_FILE" ]; then
        log "STOP file detected, exiting"
        rm -f "$STOP_FILE"
        break
    fi

    # Submit successor early (3h before limit) so it queues while we work
    if [ "$remaining" -lt "$SUCCESSOR_LEAD_TIME" ] && [ "$SUCCESSOR_SUBMITTED" = false ]; then
        submit_successor
    fi

    # If successor is running, exit immediately (we're between jobs here)
    if [ "$SUCCESSOR_SUBMITTED" = true ] && check_successor_running; then
        local succ_node
        succ_node=$(squeue -h -j "$SUCCESSOR_ID" -o '%N' 2>/dev/null || echo unknown)
        log "Successor $SUCCESSOR_ID running on $succ_node. Handing off."
        break
    fi

    # Hard cutoff: stop claiming near time limit
    if [ "$remaining" -lt "$CLAIM_CUTOFF" ]; then
        log "Time limit approaching (${remaining}s left), stopping claims"
        submit_successor
        break
    fi

    # Find oldest pending job
    job_file=$(ls -1tr "$QUEUE/pending/"*.job 2>/dev/null | head -1 || true)

    if [ -z "$job_file" ]; then
        # Idle timeout: exit after 3h idle to release GPU
        local now_epoch
        now_epoch=$(date +%s)
        if [ $((now_epoch - IDLE_SINCE)) -gt "$IDLE_TIMEOUT" ]; then
            log "Idle for ${IDLE_TIMEOUT}s, exiting to release GPU"
            break
        fi
        write_heartbeat
        sleep 5
        continue
    fi

    base=$(basename "$job_file")
    run_id=$(job_field "$job_file" RUN_ID)
    timeout_val=$(job_field "$job_file" TIMEOUT "$DEFAULT_TIMEOUT")
    conda_env=$(job_field "$job_file" CONDA_ENV "mamba-opt")
    cmd=$(job_field "$job_file" CMD)

    if ! mv "$job_file" "$QUEUE/running/$base" 2>/dev/null; then
        continue
    fi

    local_attempts="$QUEUE/pending/${base%.job}.attempts"
    if [ -f "$local_attempts" ]; then
        mv -f "$local_attempts" "$QUEUE/running/" 2>/dev/null || true
    fi
    attempt_file="$QUEUE/running/${base%.job}.attempts"
    attempt=1
    [ -f "$attempt_file" ] && attempt=$(cat "$attempt_file")

    run_dir="$RROOT/runs/$run_id"
    log "Running $base (run_id=$run_id timeout=${timeout_val}s attempt=$attempt)"

    echo "running: $base" > "$WORKER_STATE_FILE"
    write_heartbeat

    start_time=$(date -Iseconds)
    cat > "$run_dir/status.json" <<EOFJ
{"state": "RUNNING", "exit_code": null, "start": "$start_time", "end": null, "node": "$NODE", "slurm_job_id": "$SLURM_JOB", "attempt": $attempt}
EOFJ

    (
        eval "$(conda shell.bash hook)" || true
        conda activate "$conda_env" 2>/dev/null || true
        export PATH="/usr/local/cuda-13.0/bin:$PATH"
        cd "$run_dir/code" 2>/dev/null || cd "$run_dir"
        eval "$cmd"
    ) > "$run_dir/stdout.log" 2> "$run_dir/stderr.log" &
    CMD_PID=$!

    exit_code=0
    (
        sleep "$timeout_val"
        kill $CMD_PID 2>/dev/null
    ) &
    TIMER_PID=$!

    wait $CMD_PID 2>/dev/null
    exit_code=$?

    kill $TIMER_PID 2>/dev/null
    wait $TIMER_PID 2>/dev/null || true

    if [ $exit_code -eq 137 ] || [ $exit_code -eq 143 ]; then
        exit_code=124
        log "Job $base timed out"
    fi

    end_time=$(date -Iseconds)
    state="DONE"
    [ "$exit_code" -ne 0 ] && state="FAILED"

    cat > "$run_dir/status.json" <<EOFJ
{"state": "$state", "exit_code": $exit_code, "start": "$start_time", "end": "$end_time", "node": "$NODE", "slurm_job_id": "$SLURM_JOB", "attempt": $attempt}
EOFJ

    mv -f "$QUEUE/running/$base" "$QUEUE/done/"
    rm -f "$QUEUE/running/${base%.job}.attempts"
    log "Job $base finished: state=$state exit=$exit_code"

    echo "idle" > "$WORKER_STATE_FILE"
    IDLE_SINCE=$(date +%s)
    write_heartbeat
done

log "Worker exiting (job=$SLURM_JOB successor=$SUCCESSOR_ID)"
