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

---

## e001 — Increase num_warps to improve latency hiding

**Target GPU:** NVIDIA A10G  
**Kernel:** kernels/scan_v001.py  
**Parent:** e000 (scan_v000.py)  
**Tags:** registers, num_warps, num_stages, launch_config

### Hypothesis
Increase num_warps from 1 to 4 and num_stages from 1 to 2. Move A_vals reload inside the loop to reduce live register count. More active warps per block should improve memory latency hiding.

### Prediction
~1.1–1.3x over v000 due to better latency hiding from more warps. Lower regs/thread, higher achieved occupancy.

### Implementation
- Same grid and algorithm as v000
- num_warps=4 (up from 1), num_stages=2 (up from 1)
- A_vals loaded inside loop each iteration instead of hoisted above loop

### Results

| Gate | Result | Run |
|------|--------|-----|
| G0 | PASS | harness integrity OK |
| G2 | PASS (28 shapes, 4 seeds) | 20261203-003618-check-e001 |
| G1 | PASS (env_drift=false) | 20261203-004527-bench-e001 |
| G3 | FAIL: 0.045x geomean vs CUDA (3.3x worse than v000) | 20261203-004527-bench-e001 |

**Geomean speedup vs CUDA:** 0.045x (range 0.031x – 0.091x)  
**Worst shape:** B=8 D=5120 L=512 N=16 at 0.031x  
**Best shape:** B=1 D=1536 L=512 N=16 at 0.091x

### Verdict: rejected
Stopped at G3. Massive regression — 3.3x slower than v000.

### Lesson
With BLOCK_N=16, increasing num_warps from 1 to 4 wastes resources: only 16 of 128 threads do useful work. Extra warps add register pressure and scheduling overhead without useful parallelism. For sequential-over-L design with BLOCK_N ≤ warp_size, num_warps=1 is correct. Increasing occupancy requires increasing the parallelism exposed per block (e.g., tiling D or chunking L), not just adding warps.
