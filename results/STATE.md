# STATE.md

## Current Phase
Phase B complete. Baselines frozen for NVIDIA A10G (2 nodes, cross-node noise finalized). Waiting for harness lock.

## Worker
- Job 27855, node gpu-dy-gpu-cr-1, GPU: NVIDIA A10G, single instance (pid 60548, flock verified)
- sbatch runs `sleep infinity`; worker started via `start_worker.sh`

## Current Best
None yet (no Triton kernels)

## In-Flight Runs
None

## Baseline Summary (NVIDIA A10G)
- Measured bandwidth: 474.5 GB/s (spec 600)
- CUDA kernel: 14-44% of measured BW; all N≤64 BW-bound, N=128 compute-bound
- Cross-node noise: CV ≤ 1.3% across 2 A10G nodes. Most shapes 2% band; B8_D5120_L512 at 2.57%.
- Tolerances: max-normalized tol 4.8e-3 to 7.3e-3; mean-ratio tol ~2.8e-3 (no floor)
- ncu: 128 regs/thread, 33% occupancy, 42% DRAM, no shared memory

## Next Step
1. Human locks harness
2. Begin Triton kernel development

## Open Questions
- None
