# STATE.md

## Current Phase
Phase B complete. Baselines frozen for NVIDIA A10G. Waiting for harness review and lock.

## Current Best
None yet (no Triton kernels)

## In-Flight Runs
None

## Experiment In Progress
None

## Baseline Summary (NVIDIA A10G)
- Measured bandwidth: 474.5 GB/s (spec 600)
- CUDA kernel range: 98-16499 µs across shapes
- CUDA kernel bandwidth: 31-210 GB/s (7-44% of measured BW)
- Tolerances: CUDA vs FP32 ref max_abs up to 7.6 (large shapes, BF16 accumulation)
- ncu profiles: 4 shapes collected
- Cross-node noise: pending (single node so far)

## Next Step
1. Human reviews and locks harness (`chmod -R a-w harness/`, regenerate MANIFEST.sha256)
2. When successor worker starts on new node: rerun CUDA timing for cross-node noise bands
3. Begin Phase C: write first Triton kernel

## Open Questions
- %BW in BASELINE.md shows 0.0% because CUDA timing ran before peak.json was in the snapshot. Numbers are correct in the raw data; recompute in post-processing.

## Worker
- Job 27688, node gpu-dy-gpu-cr-7, GPU: NVIDIA A10G
- Started 2026-12-02T15:19 UTC
