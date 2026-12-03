# STATE.md

## Current Phase
Phase B complete. Baselines frozen for NVIDIA A10G. Waiting for harness lock.

## Worker
- Job 27852, node gpu-dy-gpu-cr-1, GPU: NVIDIA A10G
- Successor of job 27688 (gpu-dy-gpu-cr-7, also A10G). Handoff 2026-12-03T01:30 UTC.
- Job 27688 still allocated but should self-terminate.

## Current Best
None yet (no Triton kernels)

## In-Flight Runs
None

## Baseline Summary (NVIDIA A10G)
- Measured bandwidth: 474.5 GB/s (spec 600)
- CUDA kernel: 14-44% of measured BW (geomean 28%), all N=16 shapes BW-bound
- N=128 is compute-bound (AI=125 > ridge=66)
- Normalized tolerance: ~3e-3 across shapes (< 1 BF16 ULP)
- ncu: 128 regs/thread, 33% occupancy, no shared memory, 42% DRAM throughput
- Cross-node noise: pending (need timing on new node gpu-dy-gpu-cr-1)

## Next Step
1. Human locks harness
2. Rerun CUDA timing on gpu-dy-gpu-cr-1 for cross-node noise bands
3. Begin Triton kernel development

## Open Questions
- None
