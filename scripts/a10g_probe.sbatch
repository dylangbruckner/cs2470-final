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

# ---- Env setup ----
eval "$(conda shell.bash hook)"
conda activate mamba-opt
export PATH=/usr/local/cuda-13.0/bin:$PATH

# ---- GPU check ----
GPU_MODEL=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
NODE=$(hostname)
echo "Node: $NODE  GPU: $GPU_MODEL"

if [[ "$GPU_MODEL" != *"A10G"* ]]; then
    echo "Not an A10G ($GPU_MODEL on $NODE). Exiting."
    exit 0
fi

echo "=== A10G detected. Running e024-a10g probe ==="

TIMESTAMP=$(date +%Y%m%d-%H%M%S)
EXP_ID="e024-a10g"
IMPL="kernels/scan_v022.py"
GIT_SHA="__GIT_SHA__"
SUBMIT_TIME="__SUBMIT_TIME__"
SLURM_JOB="$SLURM_JOB_ID"

# ---- Helper: create run dir with meta.json and status.json ----
create_run() {
    local kind="$1" run_id="$2" cmd_str="$3"
    local run_dir="$RROOT/runs/$run_id"
    mkdir -p "$run_dir"

    cat > "$run_dir/meta.json" <<EOF
{
  "run_id": "$run_id",
  "kind": "$kind",
  "exp_id": "$EXP_ID",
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

# Symlink the code snapshot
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
REF_RUN_ID="${TIMESTAMP}-bench-referee"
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

echo ""
echo "=== Probe complete ==="
echo "Check run:    $CHECK_RUN_ID"
echo "Bench run:    $BENCH_RUN_ID"
echo "Referee run:  $REF_RUN_ID"
echo "GPU: $GPU_MODEL  Node: $NODE"
