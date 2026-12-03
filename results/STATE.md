# STATE.md

## Current Phase
Phase B complete. Baselines frozen for NVIDIA A10G (2 nodes). Waiting for harness lock.

## Worker
- Job 27943, node gpu-dy-gpu-cr-1, GPU: NVIDIA A10G
- Single instance: PID 72983, flock verified
- sbatch runs `exec bash worker.sh`; successor auto-chains via sbatch

## Current Best
None yet (no Triton kernels)

## In-Flight Runs
None

## Baseline Summary (NVIDIA A10G)
- Measured bandwidth: 474.5 GB/s (spec 600)
- CUDA kernel: 14-44% of measured BW; all N≤64 BW-bound, N=128 compute-bound
- Cross-node noise: rel_diff ≤ 1.3%; noise band = max(2%, 2×max(rel_diff, within_cv)); small shapes up to 10.7%
- Tolerances: max-normalized tol 4.8e-3 to 7.3e-3; mean-ratio tol ~2.8e-3 (no floor)
- ncu: 128 regs/thread, 33% occupancy, 42% DRAM, no shared memory

## Next Step
1. Human locks harness
2. Begin Triton kernel development

## Open Questions
- None
