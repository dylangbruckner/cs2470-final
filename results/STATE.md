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

## Last Completed Experiment
- e000: accepted. All gates passed. 0.147x geomean vs CUDA.

## Baseline Summary (NVIDIA A10G)
- Measured bandwidth: 474.5 GB/s (spec 600)
- CUDA kernel: 14-44% of measured BW; all N≤64 BW-bound, N=128 compute-bound
- Cross-node noise: rel_diff ≤ 1.3%; noise band = max(2%, 2×max(rel_diff, within_cv)); small shapes up to 10.7%
- Tolerances: max-normalized tol 4.8e-3 to 7.3e-3; mean-ratio tol ~2.8e-3 (no floor)
- ncu: 128 regs/thread, 33% occupancy, 42% DRAM, no shared memory

## Next Step
Launch agent_loop.sh for autonomous optimization

## Open Questions
- None
