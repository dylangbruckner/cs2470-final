#!/bin/bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RROOT=/shared/home/dyb587/mamba-opt
ENV_FILE="$REPO_DIR/.env"
RSYNC_EXCLUDE=".git/ results/runs/ results/agent_logs/ third_party/ labs/ .env"
SSH_OPTS="-o BatchMode=yes -o ConnectTimeout=15"
RSYNC_SSH="ssh $SSH_OPTS"

# Retry: every 2 min, up to 10 min
MAX_RETRIES=5
RETRY_INTERVAL=120

# Wrapper: ssh that maps failures to exit 75
run_ssh() {
    local rc=0
    ssh $SSH_OPTS hu "$@" || rc=$?
    case $rc in
        0) return 0;;
        255) return 75;;  # connection refused / timeout / broken pipe
        *) return $rc;;
    esac
}

# Wrapper: rsync that maps failures to exit 75
run_rsync() {
    local rc=0
    rsync -az --timeout=30 -e "$RSYNC_SSH" "$@" || rc=$?
    case $rc in
        0) return 0;;
        12|30|35|255) return 75;;  # protocol/timeout/connection errors
        *) return $rc;;
    esac
}

load_jobid() {
    JOBID=""
    if [ -f "$ENV_FILE" ]; then
        JOBID=$(grep '^JOBID=' "$ENV_FILE" 2>/dev/null | cut -d= -f2 || true)
    fi
}

check_reachable() {
    ssh $SSH_OPTS hu true &>/dev/null
}

wait_reachable() {
    for i in $(seq 1 $MAX_RETRIES); do
        if check_reachable; then
            return 0
        fi
        echo "SSH unreachable, retry $i/$MAX_RETRIES in ${RETRY_INTERVAL}s..." >&2
        sleep "$RETRY_INTERVAL"
    done
    echo "Cluster unreachable after $MAX_RETRIES retries" >&2
    return 1
}

cmd_submit() {
    local kind="" exp="" timeout="" cmd_args=()
    while [ $# -gt 0 ]; do
        case "$1" in
            --kind) kind="$2"; shift 2;;
            --exp) exp="$2"; shift 2;;
            --timeout) timeout="$2"; shift 2;;
            --) shift; cmd_args=("$@"); break;;
            *) echo "Unknown option: $1" >&2; exit 1;;
        esac
    done

    if [ -z "$kind" ] || [ -z "$exp" ]; then
        echo "Usage: remote.sh submit --kind <kind> --exp <exp_id|none> [--timeout S] -- <cmd...>" >&2
        exit 1
    fi

    if ! wait_reachable; then exit 75; fi

    bash "$REPO_DIR/scripts/gpu_alloc.sh" >&2 || {
        rc=$?
        [ $rc -eq 75 ] && exit 75
        exit $rc
    }

    local run_id
    run_id="$(date +%Y%m%d-%H%M%S)-${kind}-${exp}"
    local run_dir="$RROOT/runs/$run_id"

    run_ssh "mkdir -p $run_dir/code" || exit 75

    local exclude_args=""
    for ex in $RSYNC_EXCLUDE; do
        exclude_args="$exclude_args --exclude=$ex"
    done
    run_rsync $exclude_args "$REPO_DIR/" "hu:$run_dir/code/" || exit 75

    local git_sha dirty_flag code_diff=""
    git_sha=$(cd "$REPO_DIR" && git rev-parse HEAD 2>/dev/null || echo "unknown")
    dirty_flag=$(cd "$REPO_DIR" && git diff --quiet HEAD 2>/dev/null && echo "false" || echo "true")
    if [ "$dirty_flag" = "true" ]; then
        code_diff=$(cd "$REPO_DIR" && git diff HEAD 2>/dev/null | head -5000 || true)
    fi

    local submit_time cmd_str
    submit_time=$(date -Iseconds)
    cmd_str="${cmd_args[*]}"

    # Build cmd JSON value safely via stdin to handle quotes
    local cmd_json
    cmd_json=$(printf '%s' "$cmd_str" | python3 -c "import json,sys; print(json.dumps(sys.stdin.read()))" 2>/dev/null) || cmd_json="\"$cmd_str\""

    run_ssh "cat > $run_dir/meta.json" <<EOFMETA || exit 75
{
  "run_id": "$run_id",
  "kind": "$kind",
  "exp_id": "$exp",
  "cmd": $cmd_json,
  "git_sha": "$git_sha",
  "dirty": $dirty_flag,
  "submit_time": "$submit_time"
}
EOFMETA

    if [ -n "$code_diff" ]; then
        echo "$code_diff" | run_ssh "cat > $run_dir/code.diff" || true
    fi

    run_ssh "cat > $run_dir/status.json" <<EOFSTATUS || exit 75
{"state": "QUEUED", "exit_code": null, "start": null, "end": null, "node": null, "slurm_job_id": null, "attempt": 0}
EOFSTATUS

    # Default timeout if not specified
    timeout="${timeout:-7200}"
    local inner_timeout=$((timeout - 60))
    [ "$inner_timeout" -lt 60 ] && inner_timeout=60

    # Write the raw command to cmd.sh so quotes are safe
    run_ssh "cat > $run_dir/cmd.sh" <<< "$cmd_str" || exit 75

    # CMD: set RUN_DIR/PYTHONPATH, inner timeout kills process group on hang
    local wrapped_cmd="export RUN_DIR=$run_dir PYTHONPATH=$run_dir/code; timeout -k 60 $inner_timeout bash $run_dir/cmd.sh"

    local job_content="RUN_ID=$run_id
CONDA_ENV=mamba-opt
TIMEOUT=$timeout
CMD=$wrapped_cmd"

    run_ssh "cat > $RROOT/queue/pending/${run_id}.job.tmp && mv $RROOT/queue/pending/${run_id}.job.tmp $RROOT/queue/pending/${run_id}.job" <<< "$job_content" || exit 75

    # Only the run_id goes to stdout; everything else is stderr
    echo "$run_id"
}

cmd_wait() {
    local run_id="$1"
    shift
    local timeout=43200
    while [ $# -gt 0 ]; do
        case "$1" in
            --timeout) timeout="$2"; shift 2;;
            *) shift;;
        esac
    done

    local start_time=$(date +%s)
    local backoff=5
    local last_status_print=0

    while true; do
        local now=$(date +%s)
        local elapsed=$((now - start_time))
        if [ "$elapsed" -gt "$timeout" ]; then
            echo "Timed out waiting for $run_id after ${elapsed}s" >&2
            exit 124
        fi

        if ! check_reachable; then
            echo "SSH unreachable, retrying in ${RETRY_INTERVAL}s..." >&2
            sleep "$RETRY_INTERVAL"
            backoff=5
            continue
        fi

        local status_raw
        status_raw=$(run_ssh "cat $RROOT/runs/$run_id/status.json 2>/dev/null" 2>/dev/null || true)
        if [ -z "$status_raw" ]; then
            sleep "$backoff"
            continue
        fi

        local state
        state=$(echo "$status_raw" | python3 -c "import sys,json; print(json.load(sys.stdin).get('state',''))" 2>/dev/null || true)

        case "$state" in
            DONE)
                echo "Run $run_id: DONE" >&2
                bash "$REPO_DIR/scripts/pull_results.sh" >&2 || true
                exit 0
                ;;
            FAILED)
                echo "Run $run_id: FAILED" >&2
                bash "$REPO_DIR/scripts/pull_results.sh" >&2 || true
                exit 1
                ;;
            INTERRUPTED)
                echo "Run $run_id: INTERRUPTED" >&2
                bash "$REPO_DIR/scripts/pull_results.sh" >&2 || true
                exit 1
                ;;
            RUNNING)
                if [ $((now - last_status_print)) -gt 60 ]; then
                    echo "Run $run_id: RUNNING (${elapsed}s elapsed)" >&2
                    last_status_print=$now
                fi
                ;;
            QUEUED)
                if [ $((now - last_status_print)) -gt 120 ]; then
                    echo "Run $run_id: QUEUED (${elapsed}s elapsed)" >&2
                    load_jobid
                    if [ -n "$JOBID" ]; then
                        local wstate
                        wstate=$(run_ssh "squeue -h -j $JOBID -o '%t %r'" 2>/dev/null || true)
                        [ -n "$wstate" ] && echo "  Worker: $wstate" >&2
                    fi
                    last_status_print=$now
                fi
                ;;
        esac

        sleep "$backoff"
        [ "$backoff" -lt 30 ] && backoff=$((backoff + 5))
    done
}

cmd_run() {
    local from_snapshot=""
    local args=()

    for arg in "$@"; do
        if [ "$arg" = "--from-snapshot" ]; then
            from_snapshot="next"
            continue
        fi
        if [ "$from_snapshot" = "next" ]; then
            from_snapshot="$arg"
            continue
        fi
        args+=("$arg")
    done

    if [ -n "$from_snapshot" ] && [ "$from_snapshot" != "next" ]; then
        local orig_run_id="$from_snapshot"
        local kind="check" exp="none"
        local i=0
        while [ $i -lt ${#args[@]} ]; do
            case "${args[$i]}" in
                --kind) kind="${args[$((i+1))]}"; i=$((i+2));;
                --exp) exp="${args[$((i+1))]}"; i=$((i+2));;
                *) i=$((i+1));;
            esac
        done

        local new_run_id
        new_run_id="$(date +%Y%m%d-%H%M%S)-${kind}-${exp}"
        local new_dir="$RROOT/runs/$new_run_id"

        if ! wait_reachable; then exit 75; fi
        bash "$REPO_DIR/scripts/gpu_alloc.sh" >&2 || { [ $? -eq 75 ] && exit 75; exit $?; }

        run_ssh "mkdir -p $new_dir && cp -r $RROOT/runs/$orig_run_id/code $new_dir/code" || exit 75

        local orig_cmd
        orig_cmd=$(run_ssh "python3 -c \"import json; print(json.load(open('$RROOT/runs/$orig_run_id/meta.json'))['cmd'])\"" 2>/dev/null)

        # Build cmd JSON safely
        local orig_cmd_json
        orig_cmd_json=$(printf '%s' "$orig_cmd" | python3 -c "import json,sys; print(json.dumps(sys.stdin.read()))" 2>/dev/null) || orig_cmd_json="\"$orig_cmd\""

        run_ssh "cat > $new_dir/meta.json" <<EOFMETA || exit 75
{"run_id": "$new_run_id", "kind": "$kind", "exp_id": "$exp", "cmd": $orig_cmd_json, "from_snapshot": "$orig_run_id", "submit_time": "$(date -Iseconds)"}
EOFMETA
        run_ssh "cat > $new_dir/status.json" <<EOFSTATUS || exit 75
{"state": "QUEUED", "exit_code": null, "start": null, "end": null, "node": null, "slurm_job_id": null, "attempt": 0}
EOFSTATUS

        local job_content="RUN_ID=$new_run_id
CONDA_ENV=mamba-opt
CMD=$orig_cmd"
        run_ssh "cat > $RROOT/queue/pending/${new_run_id}.job.tmp && mv $RROOT/queue/pending/${new_run_id}.job.tmp $RROOT/queue/pending/${new_run_id}.job" <<< "$job_content" || exit 75

        echo "$new_run_id"
        cmd_wait "$new_run_id"
        return
    fi

    local run_id
    run_id=$(cmd_submit "$@")
    echo "Submitted: $run_id" >&2
    cmd_wait "$run_id"
}

cmd_exec() {
    if ! check_reachable; then
        echo "Cluster unreachable" >&2
        exit 75
    fi

    load_jobid
    if [ -z "$JOBID" ]; then
        echo "No JOBID in .env" >&2
        exit 1
    fi

    local state
    state=$(run_ssh "squeue -h -j $JOBID -o '%t'" 2>/dev/null || true)
    if [ "$state" != "R" ]; then
        echo "Worker job $JOBID not running (state=$state). Cannot exec." >&2
        exit 2
    fi

    shift
    [ "${1:-}" = "--" ] && shift

    ssh $SSH_OPTS hu "srun --jobid=$JOBID --overlap $*"
}

case "${1:-}" in
    submit) shift; cmd_submit "$@";;
    wait)   shift; cmd_wait "$@";;
    run)    shift; cmd_run "$@";;
    exec)   shift; cmd_exec "$@";;
    *)
        echo "Usage: remote.sh {submit|wait|run|exec} ..." >&2
        exit 1
        ;;
esac
