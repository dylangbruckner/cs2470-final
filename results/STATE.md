# STATE.md

## Current Phase
Phase B complete. Baselines frozen for NVIDIA A10G (2 nodes). Waiting for harness lock.

## Worker
- Job 27852, node gpu-dy-gpu-cr-1, GPU: NVIDIA A10G
- Job 27688 cancelled (was idle on gpu-dy-gpu-cr-7, also A10G)

## Current Best
None yet (no Triton kernels)

## In-Flight Runs
None

## Baseline Summary (NVIDIA A10G)
- Measured bandwidth: 474.5 GB/s (spec 600)
- CUDA kernel: 14-44% of measured BW (geomean 28%), all N≤64 shapes BW-bound, N=128 compute-bound
- Cross-node noise: CV ≈ 0.000 (two A10G nodes gave identical medians). Noise band = 2% floor.
- Tolerances: max-normalized ~3e-3, mean-ratio ~1.4e-3, floor 2^-8 ≈ 3.9e-3
- ncu: 128 regs/thread, 33% occupancy, 42% DRAM throughput, no shared memory
- Per-GPU data: results/baselines/NVIDIA_A10G/ with MANIFEST.sha256

## Next Step
1. Human reviews and locks harness
2. Begin Phase C: write first Triton kernel

## Open Questions
- None
