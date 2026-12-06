#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 1:30:00
#SBATCH -J a10g-probe
#SBATCH -o /shared/home/dyb587/mamba-opt/probe_logs/probe-%j.out

set -euo pipefail

RROOT=/shared/home/dyb587/mamba-opt
mkdir -p "$RROOT/probe_logs"

# ---- Early exit if chain stopped or A10G already found ----
if [ -f "$RROOT/probe_logs/STOP_PROBE" ] || [ -f "$RROOT/probe_logs/A10G_DONE" ]; then
    echo "STOP_PROBE or A10G_DONE exists. Exiting."
    exit 0
fi

ATTEMPT="${ATTEMPT:-1}"

# ---- Env setup ----
eval "$(conda shell.bash hook)"
conda activate mamba-opt
export PATH=/usr/local/cuda-13.0/bin:$PATH

# ---- GPU check ----
GPU_MODEL=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
NODE=$(hostname)
echo "Node: $NODE  GPU: $GPU_MODEL"

# Log node/GPU/attempt to nodes.txt
echo "$(date -Iseconds) $SLURM_JOB_ID $NODE $GPU_MODEL attempt=$ATTEMPT" >> "$RROOT/probe_logs/nodes.txt"

if [[ "$GPU_MODEL" != *"A10G"* ]]; then
    echo "Not an A10G ($GPU_MODEL on $NODE)."
    if [ "$ATTEMPT" -lt 20 ]; then
        NEXT=$((ATTEMPT + 1))
        NEXT_JOB=$(sbatch --parsable --begin=now+30minutes --job-name=a10g-probe \
            --exclude="$NODE" \
            --export=ALL,ATTEMPT=$NEXT \
            "$RROOT/probe_snapshot/a10g_probe.sbatch")
        echo "Resubmitted as job $NEXT_JOB (attempt $NEXT, --begin=now+30min, --exclude=$NODE)"
        echo "$(date -Iseconds) resubmit job=$NEXT_JOB attempt=$NEXT exclude=$NODE" >> "$RROOT/probe_logs/nodes.txt"
    else
        echo "Attempt $ATTEMPT >= 20. Giving up."
        echo "$(date -Iseconds) GIVING_UP attempt=$ATTEMPT" >> "$RROOT/probe_logs/nodes.txt"
    fi
    exit 0
fi

echo "=== A10G detected (attempt $ATTEMPT). Running final-a10g probe ==="
touch "$RROOT/probe_logs/A10G_DONE"

TIMESTAMP=$(date +%Y%m%d-%H%M%S)
EXP_ID="final-a10g"
IMPL="kernels/scan_v036.py"
GIT_SHA="db71d3abbd7f1922d63d97b679e3c4a567f70bd7"
SUBMIT_TIME="$(date -Iseconds)"
SLURM_JOB="$SLURM_JOB_ID"

# ---- Helper: create run dir with meta.json and status.json ----
create_run() {
    local kind="$1" run_id="$2" cmd_str="$3" exp_label="${4:-$EXP_ID}"
    local run_dir="$RROOT/runs/$run_id"
    mkdir -p "$run_dir"

    cat > "$run_dir/meta.json" <<EOF
{
  "run_id": "$run_id",
  "kind": "$kind",
  "exp_id": "$exp_label",
  "cmd": "$cmd_str",
  "git_sha": "$GIT_SHA",
  "dirty": true,
  "submit_time": "$SUBMIT_TIME",
  "probe_job": "a10g-probe"
}
EOF

    cat > "$run_dir/status.json" <<EOF
{"state": "RUNNING", "exit_code": null, "start": "$(date -Iseconds)", "end": null, "node": "$NODE", "slurm_job_id": "$SLURM_JOB", "attempt": 1}
EOF
    echo "$run_dir"
}

# ---- Helper: finalize run status ----
finalize_run() {
    local run_dir="$1" exit_code="$2"
    local state="DONE"
    [ "$exit_code" -ne 0 ] && state="FAILED"
    cat > "$run_dir/status.json" <<EOF
{"state": "$state", "exit_code": $exit_code, "start": "$(date -Iseconds)", "end": "$(date -Iseconds)", "node": "$NODE", "slurm_job_id": "$SLURM_JOB", "attempt": 1}
EOF
}

# ---- Code snapshot ----
# Rsynced by the submitter into $RROOT/probe_snapshot/code before sbatch.
CODE_DIR="$RROOT/probe_snapshot/code"
if [ ! -d "$CODE_DIR" ]; then
    echo "ERROR: snapshot dir $CODE_DIR not found" >&2
    exit 1
fi

# ---- Step 1: check.py ----
CHECK_RUN_ID="${TIMESTAMP}-check-${EXP_ID}"
CHECK_CMD="python -u harness/check.py --impl $IMPL"
CHECK_DIR=$(create_run "check" "$CHECK_RUN_ID" "$CHECK_CMD")

ln -sfn "$CODE_DIR" "$CHECK_DIR/code" 2>/dev/null || cp -r "$CODE_DIR" "$CHECK_DIR/code"

echo "--- Running check.py ---"
rc=0
(
    export RUN_DIR="$CHECK_DIR" PYTHONPATH="$CODE_DIR"
    cd "$CODE_DIR"
    python -u harness/check.py --impl "$IMPL" 2>&1
) > "$CHECK_DIR/stdout.log" 2>"$CHECK_DIR/stderr.log" || rc=$?
finalize_run "$CHECK_DIR" "$rc"
echo "check.py exit code: $rc"
cat "$CHECK_DIR/stdout.log"
if [ "$rc" -ne 0 ]; then
    echo "check.py FAILED. Aborting probe."
    exit 1
fi

# ---- Step 2: bench.py (experiment run) ----
BENCH_RUN_ID="${TIMESTAMP}-bench-${EXP_ID}"
BENCH_CMD="python -u harness/bench.py --impl $IMPL --kind bench --exp $EXP_ID"
BENCH_DIR=$(create_run "bench" "$BENCH_RUN_ID" "$BENCH_CMD")
ln -sfn "$CODE_DIR" "$BENCH_DIR/code" 2>/dev/null || cp -r "$CODE_DIR" "$BENCH_DIR/code"

echo "--- Running bench.py (experiment) ---"
rc=0
(
    export RUN_DIR="$BENCH_DIR" PYTHONPATH="$CODE_DIR"
    cd "$CODE_DIR"
    python -u harness/bench.py --impl "$IMPL" --kind bench --exp "$EXP_ID" 2>&1
) > "$BENCH_DIR/stdout.log" 2>"$BENCH_DIR/stderr.log" || rc=$?
finalize_run "$BENCH_DIR" "$rc"
echo "bench.py (experiment) exit code: $rc"
if [ "$rc" -ne 0 ]; then
    echo "bench.py experiment FAILED. Aborting probe."
    cat "$BENCH_DIR/stderr.log"
    exit 1
fi

# ---- Step 3: bench.py (referee run) ----
REF_RUN_ID="${TIMESTAMP}-bench-referee-${EXP_ID}"
REF_CMD="python -u harness/bench.py --impl $IMPL --kind bench --exp $EXP_ID"
REF_DIR=$(create_run "bench" "$REF_RUN_ID" "$REF_CMD")
ln -sfn "$CODE_DIR" "$REF_DIR/code" 2>/dev/null || cp -r "$CODE_DIR" "$REF_DIR/code"

echo "--- Running bench.py (referee) ---"
rc=0
(
    export RUN_DIR="$REF_DIR" PYTHONPATH="$CODE_DIR"
    cd "$CODE_DIR"
    python -u harness/bench.py --impl "$IMPL" --kind bench --exp "$EXP_ID" 2>&1
) > "$REF_DIR/stdout.log" 2>"$REF_DIR/stderr.log" || rc=$?
finalize_run "$REF_DIR" "$rc"
echo "bench.py (referee) exit code: $rc"

# ---- Step 4: Transfer matrix (v021) ----
XFER1_IMPL="kernels/scan_v021.py"
XFER1_RUN_ID="${TIMESTAMP}-bench-transfer-v021"
XFER1_CMD="python -u harness/bench.py --impl $XFER1_IMPL --kind bench --exp transfer"
XFER1_DIR=$(create_run "bench" "$XFER1_RUN_ID" "$XFER1_CMD" "transfer")
ln -sfn "$CODE_DIR" "$XFER1_DIR/code" 2>/dev/null || cp -r "$CODE_DIR" "$XFER1_DIR/code"

echo "--- Running bench.py transfer v021 ---"
rc=0
(
    export RUN_DIR="$XFER1_DIR" PYTHONPATH="$CODE_DIR"
    cd "$CODE_DIR"
    python -u harness/bench.py --impl "$XFER1_IMPL" --kind bench --exp transfer 2>&1
) > "$XFER1_DIR/stdout.log" 2>"$XFER1_DIR/stderr.log" || rc=$?
finalize_run "$XFER1_DIR" "$rc"
echo "bench.py transfer v021 exit code: $rc"

# ---- Step 5: Transfer matrix (v025) ----
XFER2_IMPL="kernels/scan_v025.py"
XFER2_RUN_ID="${TIMESTAMP}-bench-transfer-v025"
XFER2_CMD="python -u harness/bench.py --impl $XFER2_IMPL --kind bench --exp transfer"
XFER2_DIR=$(create_run "bench" "$XFER2_RUN_ID" "$XFER2_CMD" "transfer")
ln -sfn "$CODE_DIR" "$XFER2_DIR/code" 2>/dev/null || cp -r "$CODE_DIR" "$XFER2_DIR/code"

echo "--- Running bench.py transfer v025 ---"
rc=0
(
    export RUN_DIR="$XFER2_DIR" PYTHONPATH="$CODE_DIR"
    cd "$CODE_DIR"
    python -u harness/bench.py --impl "$XFER2_IMPL" --kind bench --exp transfer 2>&1
) > "$XFER2_DIR/stdout.log" 2>"$XFER2_DIR/stderr.log" || rc=$?
finalize_run "$XFER2_DIR" "$rc"
echo "bench.py transfer v025 exit code: $rc"

echo ""
echo "=== Probe complete ==="
echo "Check run:       $CHECK_RUN_ID"
echo "Bench run:       $BENCH_RUN_ID"
echo "Referee run:     $REF_RUN_ID"
echo "Transfer v021:   $XFER1_RUN_ID"
echo "Transfer v025:   $XFER2_RUN_ID"
echo "GPU: $GPU_MODEL  Node: $NODE"
