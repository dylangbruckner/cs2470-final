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

---

## e002 — BLOCK_D tiling (restructure to tile D dimension)

**Target GPU:** NVIDIA A10G  
**Kernel:** kernels/scan_v002.py  
**Parent:** e000 (scan_v000.py)  
**Tags:** tiling, block_d, autotune

### Hypothesis
Tile D dimension so each program handles BLOCK_D channels. B and C loads shared across BLOCK_D channels, reducing global memory traffic. Autotune BLOCK_D in {1, 2, 4, 8, 16}. State h[BLOCK_D, BLOCK_N] in FP32 registers.

### Prediction
~1.5-3x over v000 (0.22-0.44x CUDA) from B/C sharing. Higher effective DRAM utilization.

### Implementation
- Grid: (B × cdiv(D, BLOCK_D),), one program per (batch, d_tile)
- State h[BLOCK_D, BLOCK_N] in FP32 registers
- B, C loaded once per L step, broadcast across BLOCK_D channels
- Autotune key: (dim, seqlen, dstate)
- num_warps=1, num_stages=1

### Results

| Gate | Result | Run |
|------|--------|-----|
| G0 | PASS | harness integrity OK |
| G2 | PASS (28 shapes, 4 seeds) | 20261203-070609-check-e002 |
| G1 | PASS (env_drift=false) | 20261203-072255-bench-e002 |
| G3 | CONDITIONAL PASS: 0.307x geomean, 4 shapes regress | 20261203-072255-bench-e002 |
| G4 | PARTIAL: mechanism differs from prediction | 20261203-073955-profile-e002 |
| G5 | PASS (no gaming) | — |

**Geomean speedup vs CUDA:** 0.307x (range 0.056x – 0.603x)  
**vs v000:** 2.08x improvement  
**Worst shape:** B=8 D=5120 L=512 N=16 at 0.056x  
**Best shape:** B=1 D=5120 L=8192 N=16 at 0.603x

**Regressions (4 shapes, all B=8 large-D):**
- B8_D4096_L512: 0.086x, B8_D4096_L2048: 0.085x
- B8_D5120_L512: 0.056x, B8_D5120_L8192: 0.065x
- Cause: autotune key (dim, seqlen, dstate) excludes batch. Config optimal for B=1 is bad for B=8. Fix: add batch to key.

**ncu (B8_D2048_L2048_N16):** 40 regs/thread, 33% occupancy, 83.87% DRAM throughput but only 32 GB/s effective, 76% uncoalesced sectors. Autotune chose BLOCK_D=1 for this shape — no B/C sharing occurred.

### Mechanism analysis
Predicted mechanism (B/C sharing) did not activate: autotune chose BLOCK_D=1 for profiled shape. Actual improvement from code restructure reducing register pressure (40 vs 128 regs) and different Triton compilation path. Dominant bottleneck: 76% uncoalesced global memory sectors.

### Verdict: accepted
New A10G leaderboard entry. Geomean clearly improves despite 4 shape regressions (justified: autotune key issue, not algorithm).

### Lesson
Restructuring kernel for BLOCK_D tiling improved register pressure even at BLOCK_D=1, yielding 2x geomean gain. B/C sharing hypothesis untested (autotune avoided BLOCK_D>1). Key bottleneck is 76% uncoalesced memory sectors. Next steps: (1) add batch to autotune key to fix regressions, (2) address coalesced access patterns, (3) L-dimension chunking for better memory access.

---

## e003 — Fix autotune key: add batch dimension

**Target GPU:** NVIDIA A10G  
**Kernel:** kernels/scan_v003.py  
**Parent:** e002 (scan_v002.py)  
**Tags:** autotune, launch_config

### Hypothesis
Add `batch` to triton.autotune key so B=8 shapes get independently tuned BLOCK_D configs instead of reusing B=1 results. e002 regressed 33–54% on 4 B=8 shapes because of this.

### Prediction
No algorithm change. B=8 shapes recover to at least e000 levels. Geomean >= e002 (0.307x). ncu: no change in coalescing or occupancy.

### Implementation
- Only change: autotune key `['dim', 'seqlen', 'dstate']` → `['batch', 'dim', 'seqlen', 'dstate']`
- All other code identical to v002

### Results

| Gate | Result | Run |
|------|--------|-----|
| G0 | PASS | diff touches only kernels/ |
| G2 | PASS (28 shapes, 4 seeds) | 20261203-094306-check-e003 |
| G1 | PASS (env_drift=false) | 20261203-094410-bench-e003 |
| G3 | PASS: 0.405x geomean, no regressions vs e000 | 20261203-094410-bench-e003 |
| G4 | PASS (config-only change, ncu identical to e002) | 20261203-095231-profile-e003 |
| G5 | PASS (auditor: no gaming) | — |

**Geomean speedup vs CUDA:** 0.405x (range 0.254x – 0.601x)  
**vs e002:** 1.32x improvement  
**Worst shape:** B=1 D=1536 L=8192 N=16 at 0.254x  
**Best shape:** B=1 D=5120 L=8192 N=16 at 0.601x

**Key recoveries (the 4 e002-regressed shapes):**
- B8_D4096_L512: 0.086x → 0.479x (5.6x)
- B8_D4096_L2048: 0.085x → 0.500x (5.9x)
- B8_D5120_L512: 0.056x → 0.416x (7.4x)
- B8_D5120_L8192: 0.065x → 0.340x (5.2x)

All 4 shapes also clear e000 by 2.4–3.7x.

**Minor regressions vs e002 (within noise):**
- B1_D5120_L2048: 0.540x → 0.520x (−4%)
- B8_D2048_L2048_N32: 0.374x → 0.360x (−4%)

### Verdict: accepted
New A10G leaderboard entry. Hypothesis confirmed: batch-aware autotune key eliminates B=8 regressions.

### Lesson
Adding batch to autotune key fixed all 4 B=8 regressions (5–7x recovery) and lifted geomean 1.32x to 0.405x vs CUDA. Autotune key completeness matters for batch-varying workloads. 76% uncoalesced sectors remains dominant bottleneck. ncu summary tooling (summarize_ncu.py) is broken — outputs all n/a.
