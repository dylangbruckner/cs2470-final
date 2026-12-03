#!/bin/bash
# Worker script: filesystem job queue consumer for Mamba optimization runs.
# Runs inside a Slurm allocation via srun --overlap.
# Single-instance: uses a pidfile to prevent duplicates.

set -u

RROOT=/shared/home/dyb587/mamba-opt
QUEUE="$RROOT/queue"
WORKER_DIR="$RROOT/worker"
HEARTBEAT="$WORKER_DIR/heartbeat"
PIDFILE="$WORKER_DIR/worker.pid"
LOGFILE="$WORKER_DIR/worker.log"
STOP_FILE="$WORKER_DIR/STOP"
STATE_FILE="$WORKER_DIR/state"
MAX_ATTEMPTS=2
HEARTBEAT_INTERVAL=30
DEFAULT_TIMEOUT=7200
CLAIM_CUTOFF=$((DEFAULT_TIMEOUT + 600))
SUCCESSOR_LEAD_TIME=${MAMBA_SUCCESSOR_LEAD:-$((3 * 3600))}
IDLE_TIMEOUT=$((3 * 3600))

export PATH="/usr/local/cuda-13.0/bin:$PATH"
eval "$(conda shell.bash hook)" || true
mkdir -p "$QUEUE/pending" "$QUEUE/running" "$QUEUE/done" "$WORKER_DIR"

log() { echo "$(date -Iseconds) $*" >> "$LOGFILE"; }

# --- Single-instance guard via flock ---
LOCKFILE="$WORKER_DIR/worker.lock"
exec 9>"$LOCKFILE"
if ! flock -n 9; then
    echo "Another worker holds $LOCKFILE. Exiting."
    exit 0
fi
# Lock acquired — will auto-release on exit
echo $$ > "$PIDFILE"

release_lock() {
    rm -f "$PIDFILE"
    # flock auto-releases when fd 9 closes at exit
}

GPU_MODEL=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | xargs)
NODE=$(hostname)
SLURM_JOB="${SLURM_JOB_ID:-unknown}"
JOB_START=$(date +%s)
TIME_LIMIT=${MAMBA_TIME_LIMIT:-$((12 * 3600))}
IDLE_SINCE=$JOB_START
SUCCESSOR_SUBMITTED=false
SUCCESSOR_ID=""

echo "idle" > "$STATE_FILE"
log "Worker starting: gpu=$GPU_MODEL node=$NODE job=$SLURM_JOB pid=$$"

write_heartbeat() {
    local state
    state=$(cat "$STATE_FILE" 2>/dev/null || echo "idle")
    local tmp="$HEARTBEAT.tmp.$$"
    cat > "$tmp" <<EOF
timestamp=$(date -Iseconds)
epoch=$(date +%s)
gpu_model=$GPU_MODEL
node=$NODE
slurm_job_id=$SLURM_JOB
pid=$$
state=$state
EOF
    mv -f "$tmp" "$HEARTBEAT"
}

recover_stale() {
    local job_file base attempt_file attempts run_id
    for job_file in "$QUEUE/running"/*.job; do
        [ -f "$job_file" ] || continue
        base=$(basename "$job_file")
        attempt_file="$QUEUE/running/${base%.job}.attempts"
        attempts=0
        [ -f "$attempt_file" ] && attempts=$(cat "$attempt_file")
        attempts=$((attempts + 1))

        if [ "$attempts" -ge "$MAX_ATTEMPTS" ]; then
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
    if [ "$SUCCESSOR_SUBMITTED" = true ]; then return; fi
    if command -v sbatch &>/dev/null; then
        local new_id
        new_id=$(sbatch --parsable "$RROOT/cluster/worker.sbatch" 2>/dev/null || true)
        if [ -n "$new_id" ]; then
            SUCCESSOR_SUBMITTED=true
            SUCCESSOR_ID="$new_id"
            log "Submitted successor: $new_id (remaining: $(time_remaining)s)"
        else
            log "Could not submit successor from compute node"
        fi
    fi
}

check_successor_running() {
    [ -z "$SUCCESSOR_ID" ] && return 1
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

should_stop() {
    if [ -f "$STOP_FILE" ]; then
        return 0  # STOP file present; caller breaks the loop
    fi
    return 1
}

# --- Main ---
recover_stale
write_heartbeat

# Background heartbeat
(
    while true; do
        sleep "$HEARTBEAT_INTERVAL"
        kill -0 $$ 2>/dev/null || exit 0
        write_heartbeat
    done
) &
HB_PID=$!

cleanup() {
    kill "$HB_PID" 2>/dev/null
    wait "$HB_PID" 2>/dev/null || true
    release_lock
    log "Worker exiting (job=$SLURM_JOB successor=$SUCCESSOR_ID pid=$$)"
}
trap cleanup EXIT

while true; do
    if should_stop; then
        log "STOP file detected, exiting"
        break
    fi

    local_remaining=$(time_remaining)

    if [ "$local_remaining" -lt "$SUCCESSOR_LEAD_TIME" ] && [ "$SUCCESSOR_SUBMITTED" = false ]; then
        submit_successor
    fi

    if [ "$SUCCESSOR_SUBMITTED" = true ] && check_successor_running; then
        succ_node=""
        succ_node=$(squeue -h -j "$SUCCESSOR_ID" -o '%N' 2>/dev/null || echo unknown)
        log "Successor $SUCCESSOR_ID running on $succ_node. Exiting to hand off."
        break
    fi

    if [ "$local_remaining" -lt "$CLAIM_CUTOFF" ]; then
        log "Time limit approaching (${local_remaining}s left), stopping claims"
        submit_successor
        break
    fi

    # Find oldest pending job
    job_file=""
    job_file=$(ls -1tr "$QUEUE/pending/"*.job 2>/dev/null | head -1 || true)

    if [ -z "$job_file" ]; then
        now_epoch=$(date +%s)
        # Idle timeout counts from the later of IDLE_SINCE and loop_alive mtime
        local_idle_since=$IDLE_SINCE
        if [ -f "$WORKER_DIR/loop_alive" ]; then
            loop_alive_mtime=$(stat -c %Y "$WORKER_DIR/loop_alive" 2>/dev/null || echo 0)
            if [ "$loop_alive_mtime" -gt "$local_idle_since" ]; then
                local_idle_since=$loop_alive_mtime
            fi
        fi
        if [ $((now_epoch - local_idle_since)) -gt "$IDLE_TIMEOUT" ]; then
            log "Idle for ${IDLE_TIMEOUT}s (loop_alive stale), exiting to release GPU"
            break
        fi
        write_heartbeat
        sleep 5
        continue
    fi

    base="" run_id="" timeout_val="" conda_env="" cmd=""
    base=$(basename "$job_file")
    run_id=$(job_field "$job_file" RUN_ID)
    timeout_val=$(job_field "$job_file" TIMEOUT "$DEFAULT_TIMEOUT")
    conda_env=$(job_field "$job_file" CONDA_ENV "mamba-opt")
    cmd=$(job_field "$job_file" CMD)

    if ! mv "$job_file" "$QUEUE/running/$base" 2>/dev/null; then
        continue
    fi

    attempt_file="" attempt=1
    local_attempts="$QUEUE/pending/${base%.job}.attempts"
    if [ -f "$local_attempts" ]; then
        mv -f "$local_attempts" "$QUEUE/running/" 2>/dev/null || true
    fi
    attempt_file="$QUEUE/running/${base%.job}.attempts"
    attempt=1
    [ -f "$attempt_file" ] && attempt=$(cat "$attempt_file")

    run_dir="" start_time=""
    run_dir="$RROOT/runs/$run_id"
    log "Running $base (run_id=$run_id timeout=${timeout_val}s attempt=$attempt)"

    echo "running: $base" > "$STATE_FILE"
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

    end_time="" state=""
    end_time=$(date -Iseconds)
    state="DONE"
    [ "$exit_code" -ne 0 ] && state="FAILED"

    cat > "$run_dir/status.json" <<EOFJ
{"state": "$state", "exit_code": $exit_code, "start": "$start_time", "end": "$end_time", "node": "$NODE", "slurm_job_id": "$SLURM_JOB", "attempt": $attempt}
EOFJ

    mv -f "$QUEUE/running/$base" "$QUEUE/done/"
    rm -f "$QUEUE/running/${base%.job}.attempts"
    log "Job $base finished: state=$state exit=$exit_code"

    echo "idle" > "$STATE_FILE"
    IDLE_SINCE=$(date +%s)
    write_heartbeat
done
