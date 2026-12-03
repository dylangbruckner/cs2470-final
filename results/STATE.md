# STATE.md

## Current Phase
Phase C: Triton kernel development. Harness locked.

## Worker
- Job 27943, node gpu-dy-gpu-cr-1, GPU: NVIDIA A10G
- Single instance: PID 72983, flock verified
- sbatch runs `exec bash worker.sh`; successor auto-chains via sbatch

## Current Best (NVIDIA A10G)
- e000, scan_v000.py, 0.147x geomean vs CUDA
- run_id: 20261202-235852-bench-e000

## In-Flight Runs
None

## Current Experiment
- e002: in_progress, gate G0 next
- Hypothesis: BLOCK_D tiling — share B/C loads across BLOCK_D channels
- Kernel: kernels/scan_v002.py, parent: scan_v000.py

## Last Completed Experiment
- e001: rejected. G3 fail: 0.045x geomean (3.3x worse than v000). num_warps=4 wastes threads when BLOCK_N=16.
- e000: accepted. 0.147x geomean vs CUDA.

## Baseline Summary (NVIDIA A10G)
- Measured bandwidth: 474.5 GB/s (spec 600)
- CUDA kernel: 14-44% of measured BW; all N≤64 BW-bound, N=128 compute-bound
- Cross-node noise: rel_diff ≤ 1.3%; noise band = max(2%, 2×max(rel_diff, within_cv)); small shapes up to 10.7%
- Tolerances: max-normalized tol 4.8e-3 to 7.3e-3; mean-ratio tol ~2.8e-3 (no floor)
- ncu: 128 regs/thread, 33% occupancy, 42% DRAM, no shared memory

## Agent Loop
- PID: 826591 (agent_loop.sh), launched 2026-12-03T00:16:28-05:00
- Max iterations: 10
- Log: results/agent_logs/loop_20261203-0016.log
- systemd-inhibit active (sleep/idle/lid-switch blocked)

## Next Step
Running e002 gates G0-G5.

## Open Questions
- None
