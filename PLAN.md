# PLAN.md — Mamba selective-scan optimization on NVIDIA L4

This is the spec for Claude Code. Read it fully before doing anything.

## Goal
Write the fastest *correct* Mamba1 selective-scan **forward** kernel in Triton for the NVIDIA L4 (sm_89).
- Baseline: the `mamba-ssm` CUDA kernel (`selective_scan_fn`).
- Correctness reference: `selective_scan_ref`, computed in FP32.
- Optional stretch goals, only after the primary goal is done:
  1. A `d_state` sweep (16 → 128).
  2. Retuning the Mamba2 SSD Triton kernels (`mamba_chunk_scan_combined`) for L4.
  3. End-to-end prefill speedup in mamba-130m.

The CUDA kernel already fuses softplus(Δ) + bias, the discretization, the D skip connection and the z gate. Our Triton kernel must fuse the same operations. Real wins come from:
- tile/config tuning for sm_89 (about 100 KB shared memory per SM, 58 SMs, 300 GB/s spec bandwidth)
- `d_state` > 16
- BF16 inputs/outputs with FP32 state accumulation

## Environment
- GPU commands run inside the Slurm allocation.
  - If Claude Code runs on the compute node itself, `GPU_RUN` is empty.
  - If Claude Code runs on the login node, set `GPU_RUN="srun --jobid=$SLURM_JOB_ID --overlap"` (or whatever is in `.env`).
- All scripts prefix GPU work with `$GPU_RUN`.
- `third_party/mamba` is a git submodule of state-spaces/mamba. It is read-only and used for reading source code. Pin it to the tag matching the installed `mamba-ssm` version.

## Repo layout
```
CLAUDE.md                 # short operating rules (generate from this plan)
PLAN.md                   # this file
.claude/settings.json
.claude/agents/profile-analyst.md   # read-only; turns an ncu summary into ranked bottlenecks with metric evidence
.claude/agents/auditor.md           # checks a new best for harness gaming before it is logged
prompts/iterate.md        # one autonomous optimization iteration
env/                      # environment.yml or requirements.txt + setup notes
harness/                  # LOCKED after human review
  ref.py                  # wraps selective_scan_ref (fp32) and selective_scan_fn (CUDA)
  shapes.yaml
  check.py
  bench.py
  roofline.py
kernels/                  # scan_v0.py, scan_v1.py, ... (agent-owned; never overwrite the current best)
scripts/                  # check.sh bench.sh profile.sh nsys.sh summarize_ncu.py sweep.py agent_loop.sh make_figures.py
results/
  raw/                    # *.json
  ncu/                    # *.ncu-rep *.csv *.summary.md
  agent_logs/
  LOG.md
  leaderboard.csv
report/figures/
```

## Harness requirements
### `shapes.yaml`
- `d_inner` ∈ {1536, 2048, 4096, 5120} (Mamba 130M/370M/1.4B/2.8B)
- `L` ∈ {512, 2048, 8192}
- `B` ∈ {1, 8}
- `d_state` = 16
- Plus a `d_state` sweep {16, 32, 64, 128} at d_inner=2048, L=2048, B=8.
- dtypes: BF16 inputs/outputs, FP32 A and D.

### `check.py`
- Compare against `selective_scan_ref` in FP32 on all shapes.
- Use fixed seeds plus one fresh random seed per run.
- Set each tolerance per dtype at 2× the CUDA kernel's own max error vs the FP32 reference. Measure that error once and store it in `harness/tolerances.json`.
- Return exit code 0 if every check passes, nonzero otherwise.
- `--impl <path>` checks one kernel. `--best` checks the leaderboard's best kernel.

### `bench.py`
- Use `triton.testing.do_bench`, median, with warmup. It flushes L2 between runs.
- Benchmark three implementations: ref (eager), the CUDA kernel, and the candidate.
- Bytes model:
  - u, Δ, z and out: each B·D·L in the input dtype
  - B and C: each B·N·L
  - A and D: D·N
- Report µs, GB/s, and % of measured copy bandwidth. Measured copy bandwidth is a large `copy_`, stored in `results/raw/peak.json`.
- Write JSON to `results/raw/`. Each file includes:
  - git SHA
  - GPU name, driver, and clocks (from `nvidia-smi`)
  - torch, triton and mamba-ssm versions
  - per-shape results
- `--profile-only` mode: run a few iterations with no timing, for use under ncu.

### `roofline.py`
L4 ceilings: spec bandwidth, measured bandwidth, and 30.3 TFLOPS FP32.

## Scripts
- **Locking:** every GPU command is wrapped in `flock /tmp/gpu.lock $GPU_RUN ...`.
- **`check.sh` / `bench.sh`:** thin wrappers around the harness.
- **`profile.sh <impl> <shape> <tag>`:**
  1. `ncu --set full --import-source yes -k regex:<kernel> --launch-skip 5 --launch-count 1 -f -o results/ncu/<tag>` running `bench.py --profile-only`
  2. Export with `ncu --import ... --page details --csv`
  3. Run `summarize_ncu.py`
- **`summarize_ncu.py`:** writes a summary of about 40 lines or fewer containing:
  - duration
  - DRAM % and SM %
  - achieved occupancy
  - registers per thread and shared memory per block
  - L2 hit rate
  - sectors per request
  - top 3 warp stall reasons
  - ncu rule warnings
  - deltas vs the current best's summary
- **`nsys.sh`:** `nsys profile -t cuda,nvtx --stats=true` for the end-to-end view.
- **`sweep.py`:** plain grid search over Triton configs. No agent involvement.
- **`agent_loop.sh N`:** runs N iterations. Each iteration:
  1. Runs `claude -p "$(cat prompts/iterate.md)" --max-turns 80 --output-format json --permission-mode acceptEdits > results/agent_logs/iter_<timestamp>.json`
  2. Acts as an independent referee: `harness/check.py --best && harness/bench.py --best`
  3. If the referee passes, commits. If it fails, reverts with `git checkout -- kernels/ && git clean -fdq kernels/` and logs `REVERTED`.
- **`make_figures.py`:** regenerates every figure from `results/raw` and `results/ncu`:
  1. roofline with ref / CUDA / each Triton version
  2. speedup heatmaps vs CUDA over (L × d_inner), plus a `d_state` panel
  3. before/after ncu table
  4. agent trajectory: best-so-far µs per iteration, jumps labeled by hypothesis, count of reverted attempts
  5. mamba-130m prefill breakdown (if done)

## Rules (put these in CLAUDE.md)
- NEVER modify `harness/`. If it looks wrong, write the concern to `results/LOG.md` and stop.
- Run every candidate in this order: `check.sh` → `bench.sh` → `profile.sh`.
- Never time a kernel and run ncu in the same run.
- A new best counts only if it passes check on all shapes and is more than 2% faster, beyond run-to-run noise.
- Read `results/ncu/*.summary.md` only. Never read the raw `.csv` or `.ncu-rep`.
- One hypothesis per iteration. Put each in a new file `kernels/scan_vNN.py`.
- Log every attempt in `results/LOG.md`, including failures, using this format:
  `## vNN — <hypothesis> | evidence: <ncu metric> | change: <1 line> | result: <µs, %BW per shape> | verdict | next`
- CLAUDE.md keeps a human-curated **Ideas queue**. Prefer its top untried item.

## `.claude/settings.json`
- Allow:
  - `Bash(./scripts/:*)`, `Bash(python:*)`, `Bash(git add:*)`, `Bash(git commit:*)`, `Bash(nvidia-smi:*)`, `Bash(flock:*)`, `Bash(srun:*)`
  - `Edit(kernels/**)`, `Edit(results/**)`, `Edit(report/**)`
- Deny:
  - `Edit(harness/**)`, `Write(harness/**)`
  - `Bash(git push:*)`, `Bash(rm -rf:*)`, `Bash(pip install:*)`, `Bash(scancel:*)`

## `prompts/iterate.md`
Each iteration does the following, then stops:
1. Read CLAUDE.md, the last 30 LOG entries, `leaderboard.csv`, and the best kernel's ncu summary.
2. Use the `profile-analyst` subagent.
3. Choose ONE untried hypothesis that the profile supports.
4. Implement it as the next `kernels/scan_vNN.py`.
5. Run check → bench → profile.
6. If it is a new best, run the `auditor` subagent, then update `leaderboard.csv`.
7. Append a LOG entry.
