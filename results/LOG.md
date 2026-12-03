# LOG.md — Experiment Narrative

## e000 — Simple correct Triton selective scan (baseline)

**Target GPU:** NVIDIA A10G  
**Kernel:** kernels/scan_v000.py  
**Parent:** None (first kernel)  
**Tags:** fusion, precision

### Hypothesis
Write the simplest correct Triton selective-scan forward kernel matching the CUDA fusion scope: softplus(delta+bias), discretization, sequential scan, C·h output, D skip, z gate. One program per (b, d), sequential over L, single warp, FP32 accumulation.

### Prediction
Correct on all shapes. Much slower than CUDA (~0.1–0.5x) due to no parallelism over L.

### Implementation
- Grid: (B * D,), one program per (b, d) channel
- Sequential scan over L positions
- Inner loop over N (d_state) for state update and output projection
- BF16 inputs/outputs, FP32 state accumulation
- num_warps=1, num_stages=1, BLOCK_N=next_power_of_2(dstate)

### Results

| Gate | Result | Run |
|------|--------|-----|
| G0 | PASS | harness integrity OK |
| G2 | PASS (28 shapes, 4 seeds) | 20261202-234743-check-e000 |
| G1 | PASS (env_drift=false) | 20261202-235852-bench-e000 |
| G3 | 0.147x geomean vs CUDA | 20261202-235852-bench-e000 |
| G4 | PASS (baseline, no mechanism claim) | — |
| G5 | PASS (auditor: no gaming) | — |

**Geomean speedup vs CUDA:** 0.147x (range 0.112x – 0.229x)  
**Worst shape:** B=8 D=2048 L=2048 N=128 at 0.112x  
**Best shape:** B=1 D=1536 L=512 N=16 at 0.229x

### Verdict: accepted
First correct Triton kernel. Becomes A10G leaderboard entry.

### Lesson
Sequential single-warp scan is 7x slower than CUDA's parallel chunked scan. Largest gap on batched shapes (B=8) where the sequential loop dominates. The CUDA kernel parallelizes over L within each (b,d) using CUB block scan; matching this is the primary optimization target.
