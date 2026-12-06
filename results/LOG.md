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

---

## e004 — Chunked L parallel scan with tl.associative_scan

**Target GPU:** NVIDIA A10G  
**Kernel:** kernels/scan_v004.py  
**Parent:** e003 (scan_v003.py)  
**Tags:** chunk_L, vectorize

### Hypothesis
Chunk L into tiles of BLOCK_L. Load contiguous [BLOCK_N, BLOCK_L] and [BLOCK_L] tiles for coalesced memory access (L is fastest-varying dim). Use `tl.associative_scan` within each chunk for parallel prefix scan. e003 ncu shows 76% uncoalesced sectors as dominant bottleneck.

### Prediction
2–3x over e003 (target 0.8–1.2x vs CUDA). ncu: uncoalesced sectors drop from 76% to <20%, useful DRAM GB/s rises from 32 to 100+.

### Implementation
- Grid: (B × D,), one program per (b, d) channel — BLOCK_D=1
- Outer loop over L in chunks of BLOCK_L (autotune {16, 32, 64, 128})
- Coalesced block loads of u, delta, z [BLOCK_L] and B, C [BLOCK_N, BLOCK_L]
- Softplus applied to full delta chunk
- deltaA, deltaBu computed for all (n, l) in chunk
- Padding positions masked to identity (deltaA=1, deltaBu=0)
- `tl.associative_scan` with combine (a1,b1)∘(a2,b2) = (a1·a2, a2·b1+b2)
- Carry h[BLOCK_N] propagated across chunks via prefix_a·h_carry + prefix_b
- h_carry extracted via last-column mask + sum reduction
- Output y = sum_n(C·h) + D·u, z-gated, stored contiguously

### Results

| Gate | Result | Run |
|------|--------|-----|
| G0 | PASS | diff touches only kernels/ |
| G2 | PASS (28 shapes, 4 seeds) | 20261203-102125-check-e004 |
| G1 | PASS (env_drift=false) | 20261203-102740-bench-e004 |
| G3 | PASS: 0.832x geomean, no regressions | 20261203-102740-bench-e004 |
| G4 | PASS (mechanism confirmed) | 20261203-103154-profile-e004 |
| G5 | PASS (no gaming) | — |

**Geomean speedup vs CUDA:** 0.832x (range 0.642x – 0.981x)  
**vs e003:** 2.05x improvement  
**Worst shape:** B=1 D=1536 L=512 N=16 at 0.642x  
**Best shape:** B=1 D=5120 L=8192 N=16 at 0.981x

**ncu comparison (B8_D2048_L2048_N16):**

| Metric | e003 | e004 | Change |
|--------|------|------|--------|
| Duration | 15.56 ms | 4.12 ms | 3.78x faster |
| DRAM Throughput | 5.40% | 19.90% | 3.7x |
| Memory Throughput (SOL) | 83.87% | 44.95% | No longer memory-bound |
| SM Throughput | 54.17% | 81.21% | Now compute-bound |
| Memory (abs) | 32.39 GB/s | 119.30 GB/s | 3.7x useful BW |
| Regs/Thread | 40 | 82 | 2x (chunk storage) |
| Uncoalesced sectors | 76% | 0.02% | Fixed |
| L1 Hit Rate | 98.32% | 68.32% | Less redundant loads |
| Eligible Warps | 0.85 | 2.05 | 2.4x |

### Mechanism analysis
Predicted mechanism confirmed exactly. Coalesced block loads eliminated 76% excessive sectors. Useful DRAM throughput rose 3.7x. Kernel shifted from memory-bound (83.87% memory SOL) to compute-bound (81.21% SM throughput, ALU 52.2%). Register pressure doubled (40→82) from chunk storage but no spills.

### Verdict: accepted
New A10G leaderboard entry. Largest single-experiment gain (2.05x).

### Lesson
Chunked L with `tl.associative_scan` fixed coalescing bottleneck, lifting geomean 2.05x to 0.832x vs CUDA. Key design: load contiguous [BLOCK_N, BLOCK_L] tiles along L (fastest-varying dim), parallel prefix scan within chunk, carry across chunks. New bottleneck is compute: ALU 52%, register pressure (82 regs), occupancy (33%). Next: reduce registers to raise occupancy, or increase compute efficiency via shared memory for B/C or N-tiling for large d_state.

---

## e005 — Autotune num_warps on chunked scan to raise occupancy

**Target GPU:** NVIDIA A10G
**Parent:** e004 (scan_v004.py)
**Hypothesis:** e004 occupancy limited to 33% by 16 blocks/SM cap (1 warp/block on sm_86). Autotune num_warps in {1,2,4} alongside BLOCK_L. With 2 warps/block: 16 blocks → 32 warps → 66% occupancy. v004 has [BLOCK_N, BLOCK_L] 2D work per block, enough to keep multiple warps busy.
**Prior related:** e001 (rejected num_warps=4 on v000, only 16 elements work → 112/128 threads idle). v004 has up to 2048 elements per block.

### Prediction
Timing: 1.1-1.5x over e004 (target 0.9-1.2x vs CUDA). ncu: achieved occupancy rises from 33% toward 50-66%.

### Change
Only change to v004: expand autotune configs from `BLOCK_L × {num_warps=1}` to `BLOCK_L × num_warps ∈ {1,2,4}` (12 configs total).

### Results (run_id: 20261203-105622-bench-e005)
env_drift: false. Geomean 0.8333x vs CUDA (e004 was 0.8324x = +0.11%, within 2% noise band).

No shape improved or regressed beyond noise. Autotune picked num_warps=1 for all shapes.

### Verdict: rejected
No improvement over e004. Geomean delta +0.11% is within noise band.

### Lesson
On sm_86, adding warps {2,4} to v004's chunked scan autotune does not help. Despite [BLOCK_N, BLOCK_L] 2D work per block, `tl.associative_scan` has inter-warp synchronization that outweighs occupancy gains. The 33% occupancy limit from 16 blocks/SM (1 warp/block) cannot be fixed by simply adding warps — the scan's data dependencies limit warp-level parallelism. Next: try reducing register pressure (82→<64 regs) to allow multiple blocks per SM, or stage B/C in shared memory to reduce register count.

---

## e006 — Reduce FP32 instruction count via arithmetic precomputation

**Target GPU:** NVIDIA A10G
**Parent:** e004 (scan_v004.py)
**Hypothesis:** Precompute `A_n * LOG2E` once per channel before the L loop (saves BLOCK_N*BLOCK_L multiplies per chunk) and precompute `delta * u` once per chunk as [BLOCK_L] vector then broadcast against B (saves (BLOCK_N-1)*BLOCK_L multiplies per chunk). e004 ncu shows 455M non-fused FP32 instructions, 81% SM (compute-bound), est 13.55% global speedup from reducing FP32 count.

**Predicted effect:** 5-15% speedup over e004, non-fused FP32 instruction count drops 20-30%, ALU pipe utilization drops from 52% toward 45%.

**Changes (scan_v006.py vs scan_v004.py):**
1. `A_n_log2e = A_n * LOG2E` precomputed once before loop
2. `delta_u = delta_chunk * u_chunk` precomputed per chunk as [BLOCK_L]
3. `deltaBu = delta_u[None, :] * B_chunk` — one [N,L] mul instead of two
4. `deltaA = exp2(A_n_log2e[:, None] * delta_chunk[None, :])` — one [N,L] mul instead of two
5. D skip + z gate fused into `(y + D*u) * z_silu`

### G0: Integrity
MANIFEST OK. Diff touches only kernels/ and results/.

### G1+G2: Correctness (run_id: 20261203-110909-check-e006)
All 28 shapes passed, 4 seeds each. Exit 0.

### G3: Performance (run_id: 20261203-111520-bench-e006)
env_drift: false. Geomean 0.8401x vs CUDA (e004 was 0.8324x = +0.9%, within 2% noise band).

Mixed per-shape results: some improve (B1_D1536_L8192 +10.8%), others regress (B1_D2048_L8192 -6.9%). No consistent direction.

### G4: Profile (run_id: 20261203-111942-profile-e006)
| Metric | e004 | e006 | Change |
|--------|------|------|--------|
| Duration | 4.12ms | 4.04ms | -2% |
| Registers/thread | 82 | 83 | +1 |
| Non-fused FP32 | 455M | 438M | -3.7% |
| Fused FP32 | 298M | 298M | 0% |
| ALU pipe | 52.2% | 53.3% | +1.1pp |
| SM% | 81.2% | 81.8% | +0.6pp |
| Memory throughput | 119 GB/s | 122 GB/s | +2.5% |

Instruction reduction much smaller than predicted (3.7% vs 20-30%). Triton compiler already performs CSE and constant folding on these patterns. Register count even increased by 1 (compiler allocated register for precomputed value).

### Verdict: rejected
Geomean +0.9% is within noise band. Manual arithmetic optimization redundant with Triton compiler passes.

### Lesson
Triton's compiler already optimizes redundant FP32 multiplies via CSE/constant folding. Manual precomputation of `A*LOG2E` and `delta*u` reduced non-fused FP32 by only 3.7% (455M→438M), far less than the ncu-estimated 13.55% from fusing all non-fused ops. The ncu estimate refers to converting non-fused to fused (FMA), not to removing redundant ops. To actually reduce compute: need structural changes — BLOCK_D>1 tiling to reduce grid size and share B/C loads, or N-tiling for d_state>=64.

---

## e007 — Unmasked full-chunk loop + pointer hoisting

**Target GPU:** NVIDIA A10G  
**Kernel:** kernels/scan_v007.py  
**Parent:** e004 (scan_v004.py)  
**Tags:** recompute, fusion

### Hypothesis
Reduce ALU-pipe instructions (hottest pipe 52%, handles int/compare/select/logic = 45.1% of instruction mix) by splitting L loop into unmasked full-chunks + masked remainder, and hoisting pointer arithmetic. e006 targeted wrong pipe (FP32/FMA); this targets ALU pipe directly.

### Prediction
ALU pipe drops 52% toward 46–50%. Other instruction count drops 5–15%. Duration 3–10% improvement.

### Implementation
- Split L loop: `num_full_chunks = seqlen // BLOCK_L` unmasked iterations + 1 masked remainder
- Hoist pointer blocks: precompute `u_ptrs`, `delta_ptrs`, `z_ptrs`, `out_ptrs`, `B_ptrs`, `C_ptrs` once
- Advance pointers by `BLOCK_L * stride` per iteration instead of recomputing
- Full chunks: no `l_mask`, no `tl.where` padding — loads and stores unmasked
- Remainder chunk: standard masked loads/stores with identity padding for scan

### Results

| Gate | Result | Run |
|------|--------|-----|
| G0 | PASS | harness integrity OK, diff touches only kernels/ |
| G2 | PASS (28 shapes, 4 seeds) | 20261203-122226-check-e007 |
| G1 | PASS (env_drift=false) | 20261203-122752-bench-e007 |
| G3 | PASS: 0.881x geomean, 1 regression justified | 20261203-122752-bench-e007 |
| G4 | PASS (mechanism explained: memory concurrency, not ALU) | 20261203-123138-profile-e007 |
| G5 | PASS (no gaming) | — |

**Geomean speedup vs CUDA:** 0.881x (range 0.656x – 1.063x)  
**vs e004:** 1.059x improvement (5.9%)  
**Worst shape:** B=1 D=1536 L=512 N=16 at 0.656x  
**Best shape:** B=1 D=5120 L=8192 N=16 at 1.063x  
**Shapes exceeding 1.0x vs CUDA:** 10 of 28

**1 regression vs e004:**
- B8_D2048_L2048_N128: 0.772x → 0.702x (−9.1%). Only compute-bound shape (N=128). Extra registers (82→88) may hurt this large-N case.

**ncu comparison (B8_D2048_L2048_N16):**

| Metric | e004 | e007 | Change |
|--------|------|------|--------|
| Duration | 4.12 ms | 3.92 ms | −4.9% |
| Registers/thread | 82 | 88 | +6 |
| ALU pipe | 52.2% | 52.7% | +0.5pp |
| Memory throughput | 119.3 GB/s | 125.6 GB/s | +5.3% |
| SM% | 81.2% | 83.1% | +1.9pp |
| Occupancy | 32.45% | 32.42% | flat |
| FP32 non-fused | 455M | 455M | 0% |
| Other instructions | — | 597M (43.6%) | — |

### Mechanism analysis
Predicted ALU pipe reduction did not occur (52.2% → 52.7%). Actual speedup from improved **memory instruction concurrency**: absolute throughput rose 5.3% (119→126 GB/s). Loop splitting and pointer hoisting gave the scheduler better instruction-level parallelism, allowing memory and compute to overlap more effectively. Register increase (82→88) suggests Triton unrolled more aggressively with the simpler loop structure.

### Verdict: accepted
New A10G leaderboard entry. 10 shapes now beat CUDA. N=128 regression justified: only compute-bound shape, and overall geomean +5.9% well above 2% noise band.

### Lesson
Loop splitting (unmasked full chunks + masked remainder) and pointer hoisting improve performance 5.9% via memory concurrency, not ALU reduction. The Triton compiler responds to simpler loop bodies with better unrolling and instruction scheduling. Register count rose but didn't hurt occupancy (already at 16 blocks/SM hardware max). N=128 regression suggests register pressure matters more for large dstate. Next: BLOCK_D>1 tiling on v007 base, or N-tiling for large dstate.

---

## e008 — N-inner loop with 1D associative_scan per state

**Target GPU:** NVIDIA A10G
**Parent:** e007 (scan_v007.py)
**Hypothesis:** Restructure to loop over N inside each L-chunk, doing a [BLOCK_L] 1D scan per state instead of one [BLOCK_N, BLOCK_L] 2D scan. Load u/delta/z once per chunk. Enable larger BLOCK_L (128-512) from reduced register pressure.

### Prior work
- e004: introduced chunked L with 2D associative_scan [BLOCK_N, BLOCK_L]. This experiment replaces that with N×1D scans.

### Prediction
Registers 88→60-75, total instructions down, 5-15% speedup over v007. Target 0.93-1.01x vs CUDA.

### Results
- **run_id:** 20261203-130248-bench-e008
- **Geomean:** 0.8269x vs CUDA (6.2% regression vs e007's 0.881x)
- **Worst:** B1_D2048_L512_N16 at 0.644x
- **Best:** B8_D4096_L512_N16 at 1.094x
- **1/28 shapes > 1.0x** (down from 10)

| Category | Change vs e007 |
|----------|---------------|
| L=512 shapes | +5% to +25% (improved) |
| L=2048 shapes | -3% to -18% (regressed) |
| L=8192 shapes | -8% to -23% (regressed badly) |

### Mechanism
16 separate 1D scans with per-state carry management (tl.where + tl.sum extraction per state per chunk) has higher per-chunk overhead than one batched 2D scan. Large-L shapes have more chunks, amplifying overhead. L=512 shapes benefited from register reduction enabling larger BLOCK_L configs.

### Verdict: rejected
Geomean regression well outside noise band. The batched 2D associative_scan in v007 amortizes scan startup and carry management across all N states simultaneously, which is fundamentally more efficient than N sequential 1D scans.

### Lesson
N-inner 1D scan structure is worse than batched 2D scan for Triton's associative_scan. Per-state carry management (tl.where indexing) adds O(N×BLOCK_N) overhead per chunk. The CUDA approach works because CUDA has per-thread register indexing; Triton's tensor model penalizes dynamic element access. L=512 improvement suggests register pressure reduction helps small-L shapes — pursue via BLOCK_D>1 tiling instead.

---

## e010 — Config sweep: num_stages and larger BLOCK_L

**Target GPU:** NVIDIA A10G  
**Kernel:** kernels/scan_v010.py  
**Parent:** e007 (scan_v007.py)  
**Tags:** autotune, num_stages

### Hypothesis
Widen autotune set from BLOCK_L {16,32,64,128} × num_stages=1 to BLOCK_L {32,64,128,256} × num_stages {1,2,3}. num_stages > 1 enables Triton software pipelining, overlapping next-chunk loads with current-chunk compute. v007 ncu shows long_scoreboard stalls at 20.7%, suggesting load latency bottleneck pipelining can hide.

### Prior work
- e005: tried num_warps {1,2,4} on v004 (rejected — associative_scan sync kills warp parallelism)
- e006: tried precomputing shared subexpressions (rejected — compiler already does CSE)
- num_stages and BLOCK_L=256 never tested.

### Prediction
2-5% geomean if pipelining helps large-L shapes. Autotuner picks num_stages=1 where unhelpful. No regression expected.

### Results
- **run_id:** 20261203-153716-bench-e010
- **Geomean:** 0.8144x vs CUDA (7.6% regression vs e007's 0.881x)
- **Worst:** B8_D2048_L2048_N128 at 0.1015x (catastrophic, v007: 0.702x)
- **Best:** B1_D5120_L8192_N16 at 1.060x
- **8/28 shapes >= 1.0x** (down from 10)
- **env_drift:** false

| Shape category | e010 vs v007 |
|----------------|-------------|
| N=16, L=8192 | within noise |
| N=16, L=2048 | within noise |
| N=16, L=512 | within noise |
| N=64 | 0.608x vs ~0.76x (regressed) |
| N=128 | 0.102x vs 0.702x (catastrophic) |

### Mechanism
Two compounding failures:
1. **Missing BLOCK_L=16:** Config set dropped BLOCK_L=16, which v007 uses for large-N shapes. With BLOCK_N=128, scan state [128, BLOCK_L] requires BLOCK_L×128×4=BLOCK_L×512 bytes of register space. BLOCK_L=32 → 16KB (tight), BLOCK_L=256 → 128KB (massive spills). Autotuner picked a large BLOCK_L config for N=128, causing catastrophic spills.
2. **num_stages ineffective:** Triton software pipelining requires simple load-compute-store loop bodies. The associative_scan in the loop body is too complex for pipelining to apply. No measurable improvement on any N=16 shape.

### Verdict: rejected
Geomean regression well outside noise band. Large-N shapes catastrophically hurt.

### Lesson
Config set must always include BLOCK_L=16 for large-N support. Triton's num_stages pipelining does not help kernels with complex loop bodies (associative_scan, conditional carry management). The long_scoreboard stalls (20.7%) in v007 are not addressable via software pipelining — they may require structural changes to load/compute overlap.

## e011 — BLOCK_D tiling for B/C load sharing on v007 base

**Target GPU:** NVIDIA A10G  
**Parent:** e007 (scan_v007.py)  
**Tags:** tiling, block_d, autotune, launch_config

### Evidence
Small shapes (~0.66x) are worst performers. B[N,L] and C[N,L] loaded redundantly per D-channel. With BLOCK_D>1, B/C shared across D channels via inner D-loop within chunk loop.

### Prediction
L=512 shapes: 10-20% from B/C sharing. Large-L: BLOCK_D=1, within noise. Geomean +2-5%.

### Change
scan_v011.py: Added BLOCK_D ∈ {1,2,4} to autotune. Inner D-loop within chunk loop loads B/C once per chunk, processes BLOCK_D D-channels sequentially. Carry state managed via 2D tensor [BLOCK_D, BLOCK_N] with tl.where updates. Grid: batch × ceil(dim/BLOCK_D). Prior related: e002 (BLOCK_D pre-chunking, 76% uncoalesced). Diff: e011 on coalesced v007 base; explicit inner-D loop for B/C sharing.

### Results
- **run_id:** 20261203-164059-bench-e011
- **env_drift:** false
- **Geomean vs CUDA:** 0.8812x (v007: 0.8813x, ratio: 1.00)
- **Worst:** B1_D2048_L512_N16 at 0.6415x (v007: 0.6710x, -4.4%)
- **Best:** B1_D5120_L8192_N16 at 1.0629x (v007: 1.0626x)

Selected shape deltas (beyond noise):
| Shape | v011 | v007 | Delta |
|---|---|---|---|
| B1_D1536_L8192_N16 | 0.957x | 0.815x | +14.2% |
| B8_D2048_L2048_N32 | 0.919x | 0.822x | +9.7% |
| B1_D1536_L2048_N16 | 0.803x | 0.720x | +8.4% |
| B1_D2048_L8192_N16 | 0.941x | 1.003x | -6.2% |
| B1_D2048_L2048_N16 | 0.819x | 0.865x | -4.6% |

### Verdict: rejected
Geomean within noise of v007. Multiple shapes regress beyond noise band. Inconsistent direction of BLOCK_D effect.

### Lesson
BLOCK_D tiling for B/C load sharing does not improve v007's chunked-scan performance. The carries management overhead (tl.where on 2D tensor per D-channel per chunk, repeated loads of D_val/dbias/A_n each chunk iteration) offsets memory traffic savings. Some shapes benefited from autotuner finding better BLOCK_D/BLOCK_L combos, but equally many regressed. Small-shape bottleneck is likely per-chunk scan overhead or launch-side costs, not B/C memory redundancy.

## e012 — NB-blocking with constexpr fallback to v007

**Target GPU:** NVIDIA A10G
**Parent:** e007 (scan_v007.py, 0.881x geomean)
**Prior related:** e008 (NB=1, rejected -6.2%), e009 (NB={1,2,4} runtime sel, rejected -10.4%)

### Evidence
e008 and e009 tried N-inner restructuring but both regressed. e008 used 16 separate 1D scans with runtime carry management. e009 batched NB={1,2,4} states per scan but used runtime sel matrices for carry gather/scatter. Both had high per-chunk overhead from non-constant carry operations.

Ideas queue #0 specified: (1) NB=BLOCK_N fallback with v007 code exactly, (2) constexpr-bounded loop so sel matrices fold to compile-time constants, (3) all v007 configs in autotune set, (4) BLOCK_N/NB ≤ 16 constraint.

### Prediction
NB=BLOCK_N configs within noise of v007. NB<BLOCK_N with larger BLOCK_L (256, 512) may help by reducing scan state from [BLOCK_N, BLOCK_L] to [NB, BLOCK_L]. Zero regressions guaranteed by v007 fallback configs.

### Change
New kernel scan_v012.py from v007. Constexpr if-branch: NB==BLOCK_N compiles to v007 exactly. NB<BLOCK_N path: N-inner loop via `range(NUM_N_BLOCKS)` where NUM_N_BLOCKS is constexpr, sel matrices for carry gather/scatter use constexpr offsets. Autotune: v007 configs (NB=BLOCK_N, BLOCK_L∈{16,32,64,128}) plus NB∈{2,4,8} × BLOCK_L∈{128,256,512} × num_warps∈{1,2}. Prune function filters invalid NB>BLOCK_N and BLOCK_N/NB>16.

### Results
run_id: 20261203-171902-bench-e012

| Shape | v007 | v012 | delta |
|-------|------|------|-------|
| B1_D1536_L512_N16 | 0.656x | 0.690x | +5.3% |
| B1_D1536_L2048_N16 | 0.720x | 0.825x | +14.7% |
| B1_D1536_L8192_N16 | 0.815x | 1.013x | +24.3% |
| B1_D2048_L512_N16 | 0.671x | 0.660x | -1.6% (noise) |
| B1_D2048_L2048_N16 | 0.865x | 0.885x | +2.3% |
| B1_D2048_L8192_N16 | 1.003x | 1.060x | +5.6% |
| B1_D4096_L512_N16 | 0.770x | 0.796x | +3.4% |
| B1_D4096_L2048_N16 | 0.955x | 1.029x | +7.7% |
| B1_D4096_L8192_N16 | 1.035x | 1.172x | +13.2% |
| B1_D5120_L512_N16 | 0.766x | 0.786x | +2.6% |
| B1_D5120_L2048_N16 | 1.016x | 1.080x | +6.3% |
| B1_D5120_L8192_N16 | 1.063x | 1.198x | +12.7% |
| B8_D1536_L512_N16 | 0.853x | 0.893x | +4.6% |
| B8_D1536_L2048_N16 | 1.001x | 1.080x | +7.9% |
| B8_D1536_L8192_N16 | 1.020x | 1.127x | +10.5% |
| B8_D2048_L512_N16 | 0.785x | 0.820x | +4.6% |
| B8_D2048_L2048_N16 | 0.987x | 1.087x | +10.1% |
| B8_D2048_L2048_N32 | 0.822x | 0.933x | +13.5% |
| B8_D2048_L2048_N64 | 0.792x | 0.822x | +3.9% |
| B8_D2048_L2048_N128 | 0.702x | 0.700x | -0.3% (noise) |
| B8_D2048_L8192_N16 | 1.024x | 1.137x | +11.0% |
| B8_D4096_L512_N16 | 0.895x | 0.959x | +7.2% |
| B8_D4096_L2048_N16 | 0.975x | 1.082x | +10.9% |
| B8_D4096_L8192_N16 | 1.026x | 1.122x | +9.4% |
| B8_D5120_L512_N16 | 0.762x | 0.809x | +6.2% |
| B8_D5120_L2048_N16 | 0.953x | 1.053x | +10.5% |
| B8_D5120_L8192_N16 | 1.014x | 1.126x | +11.1% |

**Geomean: 0.9516x vs CUDA** (1.0793x over v007). **Zero regressions** beyond noise band.
19 of 28 shapes now exceed 1.0x vs CUDA (up from 10).

### Profile (B8_D2048_L2048_N16)
run_id: 20261203-172524-profile-e012. On this specific shape, autotuner picked NB=BLOCK_N (v007 fallback). Duration, instructions, registers (88), occupancy (33%), memory throughput (126 GB/s) all identical to v007. The 8% geomean improvement comes from OTHER shapes where NB<BLOCK_N configs were selected with larger BLOCK_L.

### Verdict: accepted (new best)
Geomean 0.9516x vs CUDA, 7.93% over v007. Zero shape regressions. New leaderboard entry.

### Lesson
NB-blocking with constexpr fallback works where previous N-inner attempts (e008, e009) failed. Key differences: (1) v007 configs always available prevents regressions, (2) constexpr-bounded loop enables compiler to fold sel matrices, (3) wider BLOCK_L options (256, 512) reduce chunk count and per-element overhead. The autotuner does the work: it picks NB<BLOCK_N + larger BLOCK_L where it helps and falls back to NB=BLOCK_N (v007) where it doesn't. Largest wins on L=8192 shapes (10-24% improvement) from fewer chunks with larger BLOCK_L.

## e013 — Autotune stability check (measurement only)

**Target GPU:** NVIDIA A10G  
**Kernel:** kernels/scan_v012.py + kernels/scan_v007.py (no new kernel)  
**Parent:** e012  
**Tags:** autotune

### Hypothesis
Autotune stability check: measure v007 and v012 twice each in separate fresh jobs with cleared Triton caches. Motivated by red flag: e012 profile on B8_D2048_L2048_N16 showed v007 fallback config yet bench reported +10.1% over v007.

### Method
Wrote `scripts/autotune_stability.py` — single-process script that clears `~/.triton/`, triggers autotuning from scratch, captures the autotuner's chosen config per shape via the `fn.cache` dict, then does 5-trial ABAB-interleaved timing vs CUDA. Submitted 4 jobs (v007_A, v007_B, v012_A, v012_B), all on same node gpu-dy-gpu-cr-4 (A10G, job 28109).

### Results

**Geomeans (run_ids: 20261203-1750{15,51,52,53}11-bench-e013):**
| Run | Geomean vs CUDA |
|-----|----------------|
| v007_A | 0.8759x |
| v007_B | 0.8761x |
| v012_A | 0.9429x |
| v012_B | 0.9421x |

**Config stability:**
- v007: 0/28 config differences. All shapes pick BLOCK_L=64, num_warps=1.
- v012: 1/28 config differences. B8_D1536_L512_N16: BLOCK_L=512 (A) vs 256 (B), both NB=4. Speedup identical (0.880x vs 0.881x).

**Red flag shape B8_D2048_L2048_N16:**
- v007_A: 0.9850x, v007_B: 0.9920x. Config: BLOCK_L=64. Stable.
- v012_A: 1.0813x, v012_B: 1.0808x. Config: NB=4, BLOCK_L=512. Stable.
- v012 picks a real NB-blocking config (not v007 fallback). The e012 profile's v007 fallback was an ncu-perturbation artifact (ADR-014).

**v012/v007 ratio:** 1.0759x (confirmed vs 1.0793x reported in e012).

### Verdict: info (measurement only, no new kernel)
Autotuner is stable. Per-shape speedups vary ≤1.3% across runs. No pinned config table or v013 needed. Full analysis in ADR-016.

### Lesson
Triton autotuner on this kernel is highly deterministic: same configs chosen from cleared cache across independent runs. The one config flip (B8_D1536_L512: BLOCK_L 512 vs 256) produces identical timing. Profile-vs-bench config discrepancies are ncu perturbation artifacts on small shapes, not autotuner instability.

## e014 — Targeted config superset for N>=64 shapes

**Target GPU:** NVIDIA A10G  
**Kernel:** kernels/scan_v013.py (config-only change, kernel code = v012)  
**Parent:** e012 (scan_v012.py, 0.952x geomean)  
**Tags:** autotune, registers, dstate

### Hypothesis
v012's config set lacks intermediate NB values for N>=64 shapes. N=128 is stuck at NB=128 BLOCK_L=16 (255 regs, 16% occupancy, 0.74 eligible warps) with only NB=8 as an NB-blocked alternative. Adding NB in {16,32,64} with appropriate BLOCK_L (capped at NB*BLOCK_L<=2048) should enable ~128 regs and 33% occupancy.

### Prediction
N=128: 0.700x to 0.85-1.0x. N=64: 0.822x to 0.85-0.90x. N=16: unchanged. Geomean: 0.952x to 0.96-0.98x.

### Change
Strict config superset of v012. Added NB={16,32,64} × small BLOCK_L configs with NB*BLOCK_L<=2048 budget for new intermediate NB (NB>=16). Enhanced prune deduplicates. No kernel code changes — only `_configs()` and `_prune()`.

Config counts after prune: N=16: 23 (was 22), N=32: 26, N=64: 23, N=128: 19 (was 10).

### Results
- **run_id (check):** 20261203-184642-check-e014 — all 28 shapes pass, exit 0
- **run_id (bench):** 20261203-185804-bench-e014
- **env_drift:** false
- **Geomean:** 0.9477x vs CUDA (e012: 0.9516x, ratio 0.9959)

| Shape | e012 | e014 | Delta |
|-------|------|------|-------|
| B8_D2048_L2048_N128 | 0.700x | 0.708x | +1.2% |
| B8_D2048_L2048_N64 | 0.822x | 0.821x | -0.1% |
| B8_D2048_L2048_N32 | 0.933x | 0.932x | -0.1% |
| B1_D2048_L512_N16 | 0.660x | 0.656x | -0.7% |

15/28 shapes above 1.0x (down from 19, all within noise). No shape changed beyond noise band.

### Verdict: rejected
Stopped at G3. Geomean within noise of e012 (0.996x ratio). No target shape improved meaningfully.

### Lesson
Adding intermediate NB values {16,32,64} to the config set does not improve N>=64 shapes. The autotuner still prefers NB=BLOCK_N (v007 fallback) for N=128, meaning the new NB-blocked configs with smaller scan state were slower despite lower register count. Root cause: the N-inner carry management (sel gather/scatter per N-block per chunk) adds overhead proportional to NUM_N_BLOCKS = BLOCK_N/NB. For N=128 with NB=16, that's 8 N-blocks per chunk — 8× the carry overhead vs NB=128. The register/occupancy benefit (255→~128 regs, 16%→33% occupancy) does not compensate. Improving N=128 requires a fundamentally different approach: either reducing per-N-block carry overhead (direct indexing instead of sel matrices) or restructuring the scan to avoid per-N-block processing entirely.

## e015 — exp2 trim + EVEN flags (mask elimination)

**Target GPU:** NVIDIA A10G
**Parent:** e012 (scan_v012.py)
**Kernel:** scan_v014.py
**Tags:** precision, autotune, registers

### Hypothesis
(1) Precompute A_LOG2E = A*LOG2E once per program, saving 1 FMUL per [N,BLOCK_L] element per chunk. (2) Constexpr EVEN_N flag (dstate==BLOCK_N) eliminates all n_mask/n_valid runtime checks. (3) Constexpr EVEN_L flag (seqlen%BLOCK_L==0) eliminates remainder codegen. Targets v012's 44% int/compare/select ALU pipe.

### Prediction
2-5% geomean over e012 (0.952x to 0.97-1.00x). ISETP/SEL instructions down. Int/compare/select pipe 44% to ~35-40%.

### Change
Added `@triton.heuristics` for EVEN_N and EVEN_L constexpr flags. EVEN_N=True skips n_mask/n_valid computation and masked loads. EVEN_L=True skips remainder chunk codegen. Precomputed A_LOG2E = A*LOG2E once per program (outside L loop). In NB-blocked path, A loaded once for all N states and sliced per N-block via sel.

### Results
- **run_id (check):** 20261203-191202-check-e015 — all 28 shapes pass, exit 0
- **run_id (bench):** 20261203-192125-bench-e015
- **env_drift:** false
- **Geomean:** 0.9521x vs CUDA (e012: 0.9516x, ratio 1.0005)

| Shape | e012 | e015 | Delta |
|-------|------|------|-------|
| B8_D2048_L2048_N128 | 0.700x | 0.956x | **+36.7%** |
| B8_D2048_L2048_N64 | 0.822x | 0.938x | +14.1% |
| B8_D2048_L2048_N32 | 0.933x | 1.007x | +8.0% |
| B8_D4096_L512_N16 | 0.959x | 1.095x | +14.2% |
| B8_D5120_L512_N16 | 0.809x | 0.935x | +15.5% |
| B1_D5120_L8192_N16 | 1.198x | 1.104x | **-7.8%** |
| B1_D4096_L8192_N16 | 1.172x | 1.090x | -7.0% |
| B1_D1536_L8192_N16 | 1.013x | 0.913x | **-9.9%** |

15/28 shapes above 1.0x (down from 19). Mixed: N>=32 shapes improved dramatically, B=1 L=8192 shapes regressed 7-10%.

### Verdict: rejected
Stopped at G3. Geomean within noise of e012. B=1 L=8192 regressions exceed noise band.

### Lesson
EVEN_N constexpr flag dramatically helps large-N shapes (N=128: +37%, N=64: +14%) by eliminating runtime n_mask/n_valid checks that are always true. However, the EVEN heuristics change Triton's code generation enough to shift autotuner config choices on N=16 shapes, causing B=1 L=8192 regressions (~10%). The exp2 A_LOG2E precomputation had no measurable effect (confirming e006's finding that Triton CSE handles this). Future approach: apply EVEN_N only to N>=32 shapes (where BLOCK_N > dstate is possible) and keep v012 code path for N=16 shapes. Or: separate the EVEN_N improvement into a targeted N>=32 optimization without touching N=16 codegen.

## e016 — FMA cleanup: precompute delta_u and delta_log2e per chunk

**Target GPU:** NVIDIA A10G
**Parent:** e012 (scan_v012.py, 0.952x geomean)
**Kernel:** kernels/scan_v015.py

### Evidence
Ideas queue #5 (FMA cleanup). Excess FMUL +2.5/elem vs CUDA in v012 SASS profile. Prior e006 tried A*LOG2E precompute per program (rejected, compiler CSE).

### Prediction
Precomputing `delta_u = delta_chunk * u_chunk` and `delta_log2e = delta_chunk * LOG2E` as 1D [BLOCK_L] temporaries once per chunk, then broadcasting into 2D [BLOCK_N, BLOCK_L] ops, should eliminate (BLOCK_N-1) redundant FMULs per chunk per op. Expected 2-5% geomean improvement if compiler not CSE-ing across N-broadcast boundary.

### Change
In both v007-fallback and NB-blocked paths: precompute `delta_u` and `delta_log2e` before N-dimension operations. Use `delta_u[None,:] * B_chunk` instead of `delta_chunk[None,:] * B_chunk * u_chunk[None,:]`, and `A_n[:,None] * delta_log2e[None,:]` instead of `A_n[:,None] * delta_chunk[None,:] * LOG2E`. Config set identical to v012.

### Results (run 20261203-194946-bench-e016)
env_drift: false

| Shape | v015 vs CUDA | e012 vs CUDA | delta |
|-------|-------------|-------------|-------|
| Geomean (28) | 0.932x | 0.952x | **-2.1%** |
| B1_D2048_L512_N16 | 0.660x | 0.660x | 0% |
| B1_D5120_L8192_N16 | 1.125x | 1.198x | -6.1% |
| B8_D2048_L2048_N128 | 0.621x | 0.660x | -6.0% |
| B8_D2048_L8192_N16 | 1.109x | 1.109x | 0% |

13/28 shapes above 1.0x (down from 19). Overall regression across most shapes.

### Verdict: rejected
Stopped at G3. Geomean 0.9318x (0.979x of e012). Regression beyond noise band.

### Lesson
Precomputing delta_u and delta_log2e per chunk does not improve performance — Triton compiler already CSEs `delta*u` and `delta*LOG2E` across N-broadcast dimensions. The explicit precompute slightly changes register allocation and instruction scheduling, causing a net 2% regression. This confirms and extends e006's finding: manual arithmetic restructuring (both per-program and per-chunk precomputes) does not beat Triton's compiler optimizations. The excess FMUL in SASS vs CUDA comes from the scan combine function and architectural differences, not from missed CSE opportunities. FMA cleanup direction exhausted.

## e017 — Wrapper diet: in-kernel strides, contiguity assert, config cache

**Target GPU:** NVIDIA A10G  
**Parent:** e012 (scan_v012.py)  
**Ideas queue:** #1 (Wrapper diet)

### Evidence
Host overhead measured at ~103 us/call for v012 vs ~73 us for CUDA (from e013/host_overhead analysis). The gap comes from:
- 6 `.contiguous()` calls (no-op but Python overhead)
- 20 `.stride()` calls + 20 extra kernel arguments
- Triton autotuner dispatch per call (key hashing + config lookup)

### Prediction
cpu_us: ~103 to ~73 us. bench_us: minimal change for large shapes (kernel-dominated); small shapes may improve 5-10%. ncu: unchanged (identical kernel math).

### Change (scan_v016.py)
1. **In-kernel stride computation:** Removed 20 stride parameters from kernel signature. Strides computed from `batch, dim, seqlen, dstate` assuming contiguous layout. Example: `stride_bdl_b = dim * seqlen`.
2. **Contiguity assertion:** Wrapper asserts `is_contiguous()` instead of calling `.contiguous()` x6.
3. **Config cache:** Module-level `_config_cache` dict maps `(batch, dim, seqlen, dstate)` to `(config_kwargs, num_warps, num_stages)`. After first autotuned call per shape, subsequent calls use `_selective_scan_fwd_v016.fn[grid](...)` for direct JIT launch, bypassing autotuner dispatch.
4. **Kernel math:** Identical to v012. Same instruction count, registers, occupancy confirmed by ncu.

### Results

| Shape | e012 speedup | e017 speedup | delta |
|-------|-------------|-------------|-------|
| B1_D1536_L512_N16 | 0.690x | 0.990x | +43.4% |
| B1_D2048_L512_N16 | 0.660x | 0.916x | +38.7% |
| B1_D4096_L512_N16 | 0.796x | 1.040x | +30.7% |
| B1_D5120_L512_N16 | 0.786x | 1.000x | +27.3% |
| B8_D1536_L512_N16 | 0.893x | 1.045x | +17.1% |
| B8_D2048_L512_N16 | 0.820x | 0.954x | +16.3% |
| B1_D1536_L2048_N16 | 0.825x | 1.025x | +24.1% |
| B1_D2048_L2048_N16 | 0.885x | 1.011x | +14.3% |
| B1_D4096_L8192_N16 | 1.172x | 1.181x | +0.8% |
| B8_D5120_L8192_N16 | 1.126x | 1.113x | -1.2% |

**Geomean: 1.034x** vs CUDA (run_id: 20261203-201935-bench-e017)
- Previous best (e012): 0.952x. **Improvement: 8.9%**
- 21/28 shapes above 1.0x (up from 19)
- Worst: B8_D2048_L2048_N128 at 0.706x (up from 0.660x)
- **No regressions beyond 2% noise band**

ncu profile (B8_D2048_L2048_N16, run_id: 20261203-202623-profile-e017): 27.5 thread inst/elem, 255 regs, 0 spills, 65% SM, 47% memory SOL. Identical to v012 profile — confirming improvement is purely from wrapper overhead reduction.

### Mechanism
CUDA event timing (`do_bench`) records start event, then calls the Python function, then records end event. GPU-side wall time between events includes any idle time while the GPU waits for the kernel to be launched. Reducing Python dispatch overhead (fewer args, skipped .contiguous(), cached config) reduces the gap between start-event and kernel-launch, directly improving bench_us.

The effect scales inversely with kernel duration: B1_L512 shapes (kernel ~50-100 us) gained 27-43% because ~30 us dispatch overhead was a large fraction. B8_L8192 shapes (kernel ~5-15 ms) gained <2% because dispatch is <1% of total.

### Verdict: ACCEPTED (NEW BEST)
Geomean 1.034x. 8.9% improvement over e012. Zero regressions beyond noise. First time Triton geomean exceeds CUDA on A10G.

### Lesson
Triton wrapper overhead dominates small-shape benchmark timing. Reducing kernel argument count (20 strides removed), skipping redundant .contiguous() calls, and caching autotuner config for direct JIT launch saved ~30 us per call. This is especially impactful when kernel duration is <200 us. The technique is portable to any GPU since it only changes Python-side dispatch, not kernel math. Future wrapper optimizations: pre-allocate output tensor, cache grid computation.

---

## e018 — Tunable EVEN_N constexpr (salvage e015)

**Target GPU:** NVIDIA A10G
**Kernel:** kernels/scan_v017.py
**Parent:** e017 (scan_v016.py)
**Tags:** autotune, registers

### Hypothesis
Make EVEN_N a tunable constexpr config kwarg instead of a heuristic. When EVEN_N=1 (dstate==BLOCK_N), eliminate all n_mask/n_valid checks. Autotuner picks EVEN_N per shape: True for N>=32 where e015 showed +8-37%, False for N=16 where it didn't help. No A_LOG2E precompute. Wrapper diet from v016.

### Prediction
Geomean 1.05-1.07x (ceiling 1.071x from best-of e012/e015 + wrapper ratio). N>=32 shapes improve. N=16 unchanged. ncu: fewer ISETP/SEL/FSEL for EVEN_N=1 paths.

### Prior
e015 (rejected): EVEN_N as heuristic via @triton.heuristics shifted autotuner codegen on N=16 shapes (-7 to -10%). e018 differs: EVEN_N is a per-config kwarg so autotuner picks independently per shape.

### Implementation
- Added EVEN_N (0 or 1) to every Config in _configs(). Doubled config count.
- Pruning: EVEN_N=1 only valid when dstate==BLOCK_N.
- Kernel: `if EVEN_N:` branches remove n_mask/n_valid from loads, deltaA/deltaBu masking.
- Wrapper: same config cache and contiguity asserts as v016.

### Results

| Gate | Result | Run |
|------|--------|-----|
| G0 | PASS | MANIFEST OK, diff only kernels/ |
| G2 | PASS (28 shapes, 4 seeds) | 20261203-222905-check-e018 |
| G1 | PASS (env_drift=false) | 20261203-224852-bench-e018 |
| G3 | FAIL | 20261203-224852-bench-e018 |

**Geomean speedup vs CUDA:** 1.047x (28 shapes)
**vs e017 best:** +1.3% (within 2% noise band — criterion (a) fails)
**Shapes above 1.0x:** 22/28

Key per-shape changes vs e017:
| Shape | e017 | e018 | delta |
|-------|------|------|-------|
| B8_D2048_L2048_N128 | 0.706x | 0.879x | **+24.5%** |
| B8_D4096_L512_N16 | 1.047x | 1.123x | +7.2% |
| B8_D5120_L512_N16 | 0.875x | 0.946x | +8.1% |
| B8_D2048_L512_N16 | 0.954x | 1.003x | +5.1% |
| B8_D1536_L512_N16 | 1.045x | 1.106x | +5.8% |
| B1_D4096_L8192_N16 | 1.181x | 1.118x | **-5.3%** |
| B1_D5120_L2048_N16 | 1.156x | 1.122x | -2.9% |
| B1_D5120_L8192_N16 | 1.189x | 1.160x | -2.4% |
| B8_D2048_L2048_N64 | 0.830x | 0.829x | -0.0% |
| B8_D2048_L2048_N32 | 0.942x | 0.934x | -0.8% |

### G3 Failure Analysis
Two issues:
1. **Geomean +1.3% within 2% noise band.** EVEN_N helps N=128 enormously but most shapes are N=16 where EVEN_N only removes a trivial check (BLOCK_N already equals dstate).
2. **3 B=1 N=16 large shapes regress 2.4-5.3%.** Doubled config space (every config exists as EVEN_N=0 and EVEN_N=1) causes autotuner to explore more configs and pick differently. These are autotuner measurement-noise artifacts, not fundamental regressions from EVEN_N itself.
3. **N=64 unchanged (0.830 vs 0.829).** Autotuner likely kept same NB-blocked config. EVEN_N=1 variant may not have compiled faster for this shape.

### Verdict: rejected
Geomean within noise. 3 shape regressions beyond 2% band.

### Lesson
EVEN_N as constexpr dramatically helps N=128 (+24.5%, 0.706x to 0.879x) by eliminating n_valid masks in the NB-blocked inner loop. But doubling the config space (all configs duplicated with EVEN_N=0 and 1) destabilizes the autotuner on B=1 large-shape N=16 configs. N=64 did not benefit (autotuner kept EVEN_N=0 config). Future: add EVEN_N=1 only for shapes where N>=32 (not N=16 where BLOCK_N==dstate makes the mask trivially true), to avoid doubling config count on the majority of shapes. Alternatively, pin N=16 configs to EVEN_N=0 in the pruner.

---

## e019 — Targeted EVEN_N: NB>=32 configs only

**Target GPU:** NVIDIA A10G
**Parent:** e017 (scan_v016.py, current best)
**Kernel:** scan_v018.py

### Hypothesis
Restrict EVEN_N=1 to NB>=32 configs only. N=16 shapes (BLOCK_N=16, all valid NB<32) see zero extra configs — identical config space to v016. N>=32 shapes get EVEN_N=1 for their larger NB paths where mask elimination matters most. Avoids the config doubling that regressed e018.

### Prior related
- e015 (rejected): EVEN_N as heuristic shifted autotuner on N=16 shapes.
- e018 (rejected): EVEN_N as tunable for ALL configs doubled N=16 config space, regressing 3 shapes 2.4-5.3%.
- e019 diff: EVEN_N=1 only for NB>=32. N=16 shapes have only EVEN_N=0.

### Predicted effect
N>=32 shapes improve (N=128: 0.706→~0.88x). N=16 unchanged (zero new configs). Geomean: 1.034→~1.05-1.06x.

### Results

| Gate | Result | Run |
|------|--------|-----|
| G0 | PASS | diff only kernels/ and results/ |
| G2 | PASS (28 shapes, 4 seeds) | 20261203-230547-check-e019 |
| G1 | PASS (env_drift=false) | 20261203-231649-bench-e019 |
| G3 | FAIL (geomean within noise) | 20261203-231649-bench-e019 |
| G4 | Consistent | 20261203-232559-profile-e019 |

**Geomean speedup vs CUDA:** 1.039x (28 shapes)
**vs e017 best:** +0.5% (within 2% noise band — criterion (a) fails)
**Shapes above 1.0x:** 20/28
**Zero regressions beyond noise band.**

Key per-shape changes vs e017:
| Shape | e017 | e019 | delta |
|-------|------|------|-------|
| B8_D2048_L2048_N128 | 0.706x | 0.879x | **+24.5%** |
| B8_D2048_L2048_N64 | 0.830x | 0.830x | +0.0% |
| B8_D2048_L2048_N32 | 0.942x | 0.937x | -0.5% |
| B1_D2048_L512_N16 | 0.916x | 0.900x | -1.8% |
| All other N=16 shapes | | | within 1.2% |

### G4 Profile (B8_D2048_L2048_N16)
Config selected: NB=4, BLOCK_L=256, EVEN_N=0 (as expected — N=16 never gets EVEN_N=1).
Note: autotuner picked BLOCK_L=256 (vs 512 in e017) despite identical EVEN_N=0 — the EVEN_N constexpr's presence changes Triton compilation enough to shift autotuner. Occupancy 24.5% (vs 16.4% in e017). Thread inst/elem 29.2 (vs 27.5 in e017). Net timing unchanged.

### G3 Failure Analysis
Geomean +0.5% within 2% noise band. Only N=128 benefited substantially (+24.5%). N=32 and N=64 unchanged — autotuner picks NB-blocked paths (NB < 32) for these shapes, so EVEN_N=1 is not available. EVEN_N=1 only helps on the NB==BLOCK_N fallback path, which is used only for N=128 (NB=128=BLOCK_N).

The targeting worked: zero N=16 regressions (vs 3 in e018). But the EVEN_N benefit is too narrowly distributed (1/28 shapes) to move geomean past noise.

### Verdict: rejected
Geomean within noise. N=128 improvement real but insufficient for overall acceptance.

### Lesson
Targeted EVEN_N (NB>=32 only) successfully eliminates N=16 regressions from e018 while preserving N=128 gains. But EVEN_N=1 only benefits shapes where NB==BLOCK_N (the v007 fallback path), which is only N=128 among current shapes. N=32 and N=64 autotuner picks NB-blocked paths where EVEN_N=1 is unavailable. The EVEN_N constexpr changes Triton compilation even when EVEN_N=0, shifting autotuner choices (BLOCK_L=256 vs 512 on N=16). Net: EVEN_N direction exhausted after 3 attempts (e015, e018, e019). The N=128 improvement is real but cannot be harvested without also changing the NB-blocked path or the autotuner strategy. Move to other ideas: instruction attribution (Ideas #3), scan rewrite, or D-blocking.

---

## e020 — Scratch buffer carry (eliminate sel-matrix FSEL/SEL)

**Target GPU:** NVIDIA A10G
**Parent:** e017 (scan_v016.py)
**Kernel:** scan_v019.py
**Tags:** registers, layout

### Evidence
e017 ncu profile at B8_D2048_L2048_N16 (run 20261203-202623-profile-e017) shows:
- FSEL: 3.52 inst/elem (biggest single excess vs CUDA)
- SEL: 1.08 inst/elem
- Total: 27.5 inst/elem vs CUDA ~17.1
- Source: sel-matrix one-hot gather/scatter in NB-blocked carry handling

### Prediction
Replace [NB, BLOCK_N] sel-matrix with global scratch buffer (L1-resident). Each program owns BLOCK_N floats; load/store NB-slice by pointer offset.
- FSEL: 3.52 → ~0.2, SEL: 1.08 → ~0.2
- Thread inst/elem: 27.5 → ~23
- 5-10% speedup on N=16 shapes

### Change
In NB-blocked path: replaced sel-matrix carry gather (sel + tl.where + tl.sum) and scatter (scatter_sel + tl.where + tl.sum + is_updated + tl.where) with scratch_ptr load and store. v007 fallback (NB==BLOCK_N) unchanged. Wrapper allocates scratch = torch.empty(B*D*BLOCK_N, fp32).

### Results (run 20261203-235203-bench-e020)

| Shape group | e020 geomean | vs e017 | Direction |
|---|---|---|---|
| N=16 (24 shapes) | ~1.00x | 0.97x | regression |
| N=32 | 1.034x | 1.091x | +9.1% |
| N=64 | 0.960x | 1.158x | +15.8% |
| N=128 | 0.930x | 1.318x | +31.8% |
| **All 28 shapes** | **1.007x** | **0.979x** | **-2.1% regression** |

Worst: B1_D2048_L512_N16 = 0.866x (was 0.933x, -7.1%)
B1 N=16 shapes regressed 7-17% (B1_D1536_L2048: -14%, B1_D1536_L8192: -17%).
N>=32 shapes improved 9-32%.

### Verdict: rejected
Geomean regressed from 1.034x to 1.007x (2.6% regression). Fails G3.

### Lesson
Global scratch buffer carry trades register-based sel-matrix instructions for global memory load/store latency. The trade-off is BLOCK_N-dependent: for BLOCK_N=16 (N=16 shapes), the sel-matrix is only [4,16]=64 elements — cheap enough that the global load/store latency dominates. For BLOCK_N>=32, the sel-matrix grows quadratically (gather: [NB, BLOCK_N], scatter: [BLOCK_N, NB]) and the scratch buffer wins convincingly. The fix must be conditional: use scratch only when BLOCK_N >= some threshold, keeping sel-matrix for small BLOCK_N. Alternatively, the FSEL/SEL instructions for N=16 may not be the binding bottleneck (selected stall only 33.7%, not 100%) — instruction count reduction may not translate to proportional time reduction at current occupancy.

---

## e021 — Conditional scratch buffer (BLOCK_N>=32 only)

**Target GPU:** NVIDIA A10G
**Parent:** e017 (scan_v016.py)
**Kernel:** scan_v020.py
**Tags:** registers, layout

### Evidence
e020 showed scratch buffer helps N>=32 (+10-32%) but hurts N=16 (-2 to -17%). Sel-matrix cost scales with BLOCK_N; scratch cost is constant. Conditional approach should capture gains without regressions.

### Prediction
Constexpr branch in NB-blocked path: BLOCK_N>=32 uses scratch buffer (from v019), BLOCK_N<32 uses sel-matrix (from v016). Wrapper allocates scratch only when dstate>16.
- N>=32: N128 +32%, N64 +16%, N32 +10%
- N=16: identical to e017
- Geomean: ~1.052x (+1.9% over e017, borderline at 2% noise)

### Change
Three-way constexpr branch in kernel:
1. NB == BLOCK_N: v007 fallback (identical to v016)
2. NB < BLOCK_N and BLOCK_N >= 32: scratch buffer carry (from v019)
3. NB < BLOCK_N and BLOCK_N < 32: sel-matrix carry (identical to v016)

Wrapper allocates scratch only when BLOCK_N >= 32; passes zero-size tensor otherwise.

### Results (run 20261204-002615-bench-e021)

| Shape group | e021 speedup vs CUDA | vs e017 | Direction |
|---|---|---|---|
| N=16 (24-25 shapes) | ~1.03x | ~0.98x | small regression |
| N=32 | 1.033x | +9.7% | improved |
| N=64 | 0.956x | +15.3% | improved |
| N=128 | 0.930x | +31.8% | improved |
| **All 28 shapes** | **1.038x** | **+0.4%** | **within noise** |

N>=32 improvements match e020 exactly (same scratch path).
N=16 regressions of 2-6% on small B1 shapes from extra scratch_ptr parameter overhead (extra kernel argument even for paths that don't use it, plus zero-size tensor allocation).

### Verdict: rejected
Geomean +0.4% over e017 (1.038x vs 1.034x), well within 2% noise band. G3 fails criterion (a).

### Lesson
Conditional scratch captures N>=32 gains cleanly but only 3/28 shapes have N>16 — insufficient to move geomean. The small N=16 regressions (2-6% on B1 L=512) come from: (1) extra scratch_ptr in kernel signature changes autotuner codegen, (2) zero-size tensor allocation adds ~2 us Python overhead per call. Scratch buffer direction is fully exhausted: e020 (all scratch, -2.1%), e021 (conditional, +0.4%), both rejected. The N>=32 improvement is real but unharvested — it requires a future experiment where something else simultaneously improves N=16 geomean enough to absorb the extra overhead. Move to instruction attribution (Ideas #3) or scan layout changes.

---

## L4 Baseline — NVIDIA L4 baseline suite (Phase B)

**Date:** 2026-12-04
**Run ID:** 20261204-070540-baseline-none
**GPU:** NVIDIA L4 (sm_89, Ada)

### Hardware
- Spec bandwidth: 300 GB/s
- Measured bandwidth: 229.85 GB/s (77% of spec)
- SM count: 58
- FP32 TFLOPS: 30.3
- Roofline ridge point: AI = 131.8 FLOP/byte

### CUDA Timing Summary
All 28 shapes BW-bound. CUDA achieves 30-50% of measured bandwidth (62-116 GB/s).
Small shapes (B1 L=512) have elevated noise (CV up to 13%).
Large shapes (B8 L=8192) are stable (CV < 0.3%).

### Noise Bands
Single-node only (no cross-node data yet). noise_band = max(2%, 2×within_CV).
Small-shape bands are very high: B8_D4096_L512_N16 at 28%, B1_D5120_L512_N16 at 26%.
Large shapes: 2-3%. Geomean noise band effectively ~5-8% given shape mix.

### Tolerances
Identical methodology to A10G. Max normalized error 2.1e-3 to 3.6e-3, all within expected BF16 range.

### Comparison to A10G
- L4 measured BW is 230 GB/s vs A10G 475 GB/s (~2x ratio, matches spec ratio 300:600)
- CUDA kernel achieves similar %BW on both GPUs (30-50%)
- L4 has fewer SMs (58 vs 80) but newer architecture (Ada vs Ampere)
- L4 noise bands are much wider (no cross-node data)

### Next
Need seeding experiment (§8.5) before optimization can begin on L4.

## e022 — L4 seeding (§8.5)

**Target GPU:** NVIDIA L4
**Kernel:** kernels/scan_v016.py (seed winner)
**Parent:** e017 (A10G best)
**Tags:** autotune

### Procedure
Per §8.5, ran all A10G accepted kernels plus v000 on L4 to pick the fastest correct starting point.

**Candidates:** v016 (e017, A10G best), v012 (e012), v007 (e007), v004 (e004), v000 (e000).

### Correctness (G2)
All 5 candidates pass check.py on L4. No tolerance issues.
- check run_ids: 20261204-073723, 20261204-073818, 20261204-073915, 20261204-074010, 20261204-074106

### Performance (G1+G3)
No env_drift in any run. All runs on node gpu-dy-gpu-cr-1.

| Candidate | Source exp | Geomean vs CUDA | Worst | Best | Above 1x |
|-----------|-----------|-----------------|-------|------|----------|
| v016 | e017 | **0.8915x** | 0.674x (B8_D2048_L2048_N128) | 1.045x (B8_D2048_L2048_N16) | 3/28 |
| v012 | e012 | 0.8454x | 0.623x (B1_D1536_L512_N16) | 1.048x (B8_D2048_L2048_N16) | 4/28 |
| v007 | e007 | 0.7766x | 0.616x (B1_D1536_L512_N16) | 0.926x (B8_D2048_L2048_N16) | 0/28 |
| v004 | e004 | 0.7689x | 0.593x (B8_D1536_L512_N16) | 0.937x (B8_D2048_L2048_N16) | 0/28 |
| v000 | e000 | 0.1411x | 0.077x (B8_D2048_L2048_N128) | 0.198x (B1_D1536_L512_N16) | 0/28 |

bench run_ids: 20261204-081038, 20261204-081134, 20261204-081232, 20261204-081328, 20261204-081425

### Verdict: SEEDED
v016 is the fastest correct candidate on L4 at 0.891x geomean vs CUDA. L4 lineage starts from v016 (same kernel as A10G best).

### Transfer analysis
- A10G optimizations transfer directionally: v016 > v012 > v007 > v004 > v000 on both GPUs.
- Absolute speedups are lower on L4 (0.891x vs 1.034x on A10G). L4's lower BW (230 vs 475 GB/s) means the kernel spends relatively more time on memory, where Triton's advantages are smaller.
- Only 3 shapes exceed 1.0x on L4 vs 21 on A10G.
- v012 has 4 shapes above 1x (vs v016's 3) due to slight autotuning differences, but worse geomean.

### Lesson
v016 is the right seed. The 14% gap to A10G performance suggests L4-specific autotuning or architecture-specific optimizations may help.

---

## e023 — Split kernel by dstate (EVEN_N + scratch carry for N>=32)

**Target GPU:** NVIDIA L4
**Parent:** e022 (v016, L4 seed)
**Kernel:** scan_v021.py
**Ideas queue:** #1 (split kernel by dstate)

### Evidence
Prior experiments e015/e018/e019 showed EVEN_N (no n_mask) helps N>=32 dramatically (+24-37% at N=128) but shifts autotuning on N=16 shapes. e020/e021 showed scratch carry helps N>=32 (+10-32%) but adds overhead to N=16 (extra arg, allocation). Both failed because they modified the single kernel.

### Prediction
Two separate @triton.jit kernels: v016-identical for dstate<32, new kernel with EVEN_N + scratch carry for dstate>=32. Zero interference with N=16 path. Expected: N=16 unchanged, N=32 ~+10%, N=64 ~+15%, N=128 ~+32%, geomean ~+1.8%.

### Change
- `_selective_scan_fwd_small`: byte-identical to v016 kernel, handles dstate < 32
- `_selective_scan_fwd_large_n`: EVEN_N (no n_mask anywhere since dstate==BLOCK_N) + scratch-buffer carry (no sel-matrix) for dstate >= 32 (power of 2)
- Wrapper dispatches on `dstate >= 32 and (dstate & (dstate-1)) == 0`
- Also fixed scripts/profile_driver.py to handle multiple autotuners where only one is called per shape

### Results

| Shape | Seed (v016) | e023 (v021) | Delta | Verdict |
|-------|-------------|-------------|-------|---------|
| B8_D2048_L2048_N32 | 0.895x | **1.091x** | +21.9% | IMPROVED |
| B8_D2048_L2048_N64 | 0.836x | **1.041x** | +24.5% | IMPROVED |
| B8_D2048_L2048_N128 | 0.674x | **1.028x** | +52.5% | IMPROVED |
| N=16 shapes (25 total) | various | various | -5.4% to +4.6% | mostly noise |

run_id: 20261204-085349-bench-e023, env_drift: False

**Geomean: 0.9141x** vs seed 0.8915x = **+2.53%** (exceeds 2% noise band)
Shapes above 1.0x: 5/28 (up from 3/28)

### G4 Profile (B8_D2048_L2048_N128)
run_id: 20261204-090815-profile-e023
- Config: NB=8, BLOCK_L=512, num_warps=1
- 128 regs, 0 spills, 16.56% occupancy
- Thread inst/elem: 21.0 (vs ~27.5 for v016 sel-matrix at N=128)
- FSEL: 1.26 (vs ~3.52), SEL: 0.00 (vs ~1.08) — mechanism confirmed
- SM: 73.47%, Memory SOL: 66.03%
- L1 hit: 74.78%, L2 hit: 95.76% (scratch carry through L1 working)

### Verdict: ACCEPTED via G3(a)
Geomean improvement +2.53% exceeds 2% global noise band. New L4 best.

### Lesson
Splitting kernel by dstate eliminates the fundamental conflict of prior attempts: N>=32 optimizations (EVEN_N, scratch carry) no longer interfere with N=16 codegen. N=128 improved +52.5% (0.674x to 1.028x, now above CUDA). Some N=16 shapes show small autotuner variance (fresh function object = fresh autotune) but net geomean improves. Port to A10G queued.

## e024 — EVEN_N constexpr for small-N kernel

**Target GPU:** NVIDIA L4
**Kernel:** kernels/scan_v022.py
**Parent:** e023 (scan_v021.py)
**Tags:** registers, autotune, dstate

### Hypothesis
Add EVEN_N constexpr to small-N kernel (_selective_scan_fwd_small). At N=16, dstate always equals BLOCK_N (16 is a power of 2), so EVEN_N=True eliminates all n_mask/n_valid runtime checks. Prior attempts (e015, e018, e019) on a single kernel regressed N=16 by codegen interaction; split-kernel from e023 isolates the change.

### Prediction
FSEL drops ~1-2 per element from eliminated n_mask masked-load selects and tl.where identity masking. N=16 shapes improve 3-8% (issue-bound). N>=32 unchanged. Geomean: 0.914x to ~0.94-0.98x.

### Implementation
- Added `EVEN_N: tl.constexpr` parameter to `_selective_scan_fwd_small`
- Wrapper computes `EVEN_N = (dstate == BLOCK_N)` — always True for N=16
- NB==BLOCK_N path: skip n_mask on A/B/C loads when EVEN_N
- NB-blocked path: skip n_valid computation, masked loads, and identity tl.where when EVEN_N
- Remainder paths: use only l_mask (no n_mask) when EVEN_N
- Large-N kernel completely untouched

### Results

| Gate | Result | Run |
|------|--------|-----|
| G0 | PASS | Only kernels/scan_v022.py added |
| G2 | PASS (28 shapes, 4 seeds) | 20261204-094040-check-e024 |
| G1 | PASS (env_drift=false) | 20261204-095215-bench-e024 |
| G3 | **0.998x geomean vs CUDA (+9.2% over e023)** | 20261204-095215-bench-e024 |
| G4 | PASS (mechanism confirmed) | 20261204-095957-profile-e024 |
| G5 | PASS (no gaming) | auditor subagent |

**G3 acceptance: G3(a)** — geomean improvement +9.2% (0.914x → 0.998x) far exceeds 2% noise band.

#### Per-shape comparison (e024 vs e023):

| Shape | e024 (us) | e023 (us) | Change | vs CUDA |
|-------|-----------|-----------|--------|---------|
| B1_D1536_L512_N16 | 104.5 | 106.5 | +2.0% | 0.818x |
| B8_D1536_L512_N16 | 490.5 | 549.3 | +12.0% | 0.834x |
| B8_D1536_L2048_N16 | 1860.6 | 2042.8 | +9.8% | 1.060x |
| B8_D2048_L2048_N16 | 2453.5 | 2860.4 | +16.6% | 1.129x |
| B8_D2048_L8192_N16 | 9778.7 | 10958.9 | +12.1% | 1.135x |
| B1_D4096_L8192_N16 | 2538.5 | 2795.5 | +10.1% | 1.032x |
| B1_D5120_L8192_N16 | 3164.7 | 3572.7 | +12.9% | 1.054x |
| B8_D2048_L2048_N32 | 4156.9 | 4282.9 | +3.0% | 1.057x |
| B8_D2048_L2048_N64 | 7569.9 | 7575.6 | +0.1% | 1.026x |
| B8_D2048_L2048_N128 | 14496.8 | 14125.6 | -2.6% | 1.033x |

N=16 geomean: 0.993x (was 0.899x, +10.5%). N>=32: within noise (large-N kernel untouched).
16/28 shapes above 1.0x (was 5/28).

### Profile (G4): B8_D2048_L2048_N16 on L4

Three profiles, all L4, B8_D2048_L2048_N16, `_selective_scan_fwd_small`:

| Metric | v021 autotuned (BL=256) | v021 pinned (BL=512) | v022 EVEN_N (BL=512) | v021→v022 at BL=512 |
|--------|------------------------|---------------------|---------------------|---------------------|
| Config | NB=4, BL=256 | NB=4, BL=512 | NB=4, BL=512 | same config |
| Duration | 3.70 ms | 3.94 ms | 3.32 ms | −15.7% |
| Thread inst/elem | 31.5 | 29.3 | 23.8 | −18.8% |
| FSEL | 4.09 | 3.52 | 1.52 | −56.8% |
| SEL | 1.13 | 1.08 | 0.00 | eliminated |
| ISETP | 0.75 | 0.43 | 0.20 | −53.5% |
| FMUL | 5.75 | 6.19 | 6.19 | 0% |
| FFMA | 5.75 | 5.88 | 5.88 | 0% |
| FADD | 1.88 | 1.25 | 1.25 | 0% |
| SHFL | 2.50 | 2.12 | 2.12 | 0% |
| Regs/Thread (ncu) | 168 | 255 | 255 | same |
| Achieved Occupancy | 24.66% | 16.51% | 16.54% | same |
| SM% | 74.9% | 66.4% | 67.6% | |
| Mem% | 61.8% | 47.9% | 56.6% | |
| Top stall | selected 25.8% | selected 34.0% | selected 34.4% | |

run_ids: 20261204-104556-profile-e023-n16 (autotuned), 20261204-115720-profile-e023-n16-pin512 (pinned), 20261204-095957-profile-e024 (v022)

**Isolating the two effects:**
1. **EVEN_N mask removal (v021→v022 at BL=512):** Same config, same regs (255), same occupancy (16.5%). Pure instruction elimination: inst/elem 29.3→23.8 (−18.8%), FSEL −56.8%, SEL eliminated. Duration −15.7%. The compute opcodes (FMUL, FFMA, FADD, SHFL) are identical — only mask-related ops changed.
2. **BL=256→512 tile change (v021 autotuned vs pinned):** Larger tile reduces inst/elem (31.5→29.3) from fewer loop iterations, but raises regs (168→255), drops occupancy (24.7%→16.5%), and is actually 6.5% SLOWER (3.70→3.94 ms). v021 at BL=256 is faster than v021 at BL=512 — the autotuner was right.

**Combined:** EVEN_N's instruction savings (−18.8%) overcome the occupancy cost of BL=512 that those savings unlocked, netting −10.3% (3.70→3.32 ms).

profile_driver step1 had reported n_regs=76 for e024 — this was a bug: `get_kernel_regs_spills()` read from an arbitrary autotuned cache entry, not the selected config (fixed in profile_driver.py, commit e30278f).

### Verdict: ACCEPTED via G3(a)
Geomean improvement +9.2% (0.914x → 0.998x) far exceeds 2% noise band. New L4 best. Near parity with CUDA.

### Lesson
EVEN_N constexpr on the split-kernel architecture succeeds where single-kernel EVEN_N (e015/e018/e019) failed. The split isolates codegen changes to the small-N function only, preventing cross-N interference. Three-way L4 profile isolates the two effects: (1) EVEN_N mask removal at fixed BL=512 gives −18.8% inst/elem and −15.7% wall time with zero change to regs/occupancy — pure instruction win; (2) the autotuner shift from BL=256 to BL=512 is itself a regression (v021 at BL=512 is 6.5% slower than BL=256 due to occupancy drop 24.7%→16.5%), but EVEN_N's instruction savings overcome it. Combined: −10.3%. B8 shapes benefit most (+9-17%) because more programs compete for SM time, making per-program instruction count matter more. Port to A10G queued.

---

## e025 — Explicit tl.math.fma in scan combine + carry + y accumulation

**Target GPU:** NVIDIA L4
**Parent:** e024 (scan_v022.py)
**Kernel:** scan_v023.py

### Hypothesis
Replace `a*b+c` patterns with explicit `tl.math.fma(a,b,c)` in the scan combine function (`a_right * b_left + b_right`), carry application (`prefix_a * h_carry + prefix_b`), and y accumulation (`y + D_val * u_chunk`). The combine runs at every level of associative_scan; if Triton emits separate FMUL+FADD instead of FFMA, explicit FMA saves 1 instruction per combine per element.

### Prediction
Timing: 1-3% on issue-bound N=16 shapes. ncu: FMUL count drops, FFMA rises. If compiler already fuses, within noise.

### Prior related
No prior FMA experiments. e006/e016 tried arithmetic restructuring (compiler CSE), but changed expression structure. This changes instruction selection without restructuring.

### Results (run_id: 20261204-104019-bench-e025)

| Shape | e024 (speedup vs CUDA) | e025 (speedup vs CUDA) | Delta |
|-------|----------------------|----------------------|-------|
| B1_D1536_L512_N16 | 0.818x | 0.824x | +0.7% |
| B1_D1536_L8192_N16 | 0.819x | 0.850x | +3.8% IMPROVED |
| B1_D4096_L8192_N16 | 1.032x | 1.075x | +4.1% IMPROVED |
| B8_D1536_L512_N16 | 0.834x | 0.852x | +2.1% IMPROVED |
| B1_D5120_L8192_N16 | 1.054x | 1.027x | -2.6% REGRESSED |
| B8_D2048_L512_N16 | 0.868x | 0.850x | -2.2% REGRESSED |
| B8_D5120_L2048_N16 | 1.136x | 1.102x | -2.9% REGRESSED |
| **Geomean** | **0.998x** | **1.001x** | **+0.17%** |

env_drift: False. Shapes above 1.0x: 16/28. Improved beyond 2% noise: 3. Regressed beyond 2% noise: 3.

### G3 Verdict
- (a) Geomean +0.17% over best — within 2% noise band. FAIL.
- (b) Not Pareto — 3 regressions beyond noise band. FAIL.

### Verdict: REJECTED

### Lesson
Explicit `tl.math.fma` does not help: Triton compiler already fuses `a*b+c` into FFMA instructions. 3 shapes improved and 3 regressed, all consistent with autotuner variance rather than systematic change. FMA instruction selection is not a bottleneck in this kernel.

## e026 — Register cap maxnreg=128 for higher occupancy

**Target GPU:** NVIDIA L4  
**Parent:** e024 (scan_v022.py)  
**Kernel:** scan_v024.py  

### Evidence
e024 profile on L4 at B8_D2048_L2048_N16 (run 20261204-095957-profile-e024):
- ncu reports 255 regs/thread allocated (0 spills)
- Theoretical occupancy: 16.67% (8 blocks/SM, capped by 255 register request)
- With 128 regs: would allow 16 blocks/SM → 33.3% occupancy
- Stall profile: selected 34.4%, not_selected 17.5%, wait 15.8%, short_scoreboard 12.0%
- Wait + short_scoreboard = 28% potentially hideable with more resident blocks

### Prediction
N=16 shapes improve 3-8% from better latency hiding. Occupancy 16.67% → 25-33%. Autotuner picks maxnreg=128 where it helps, falls back to maxnreg=None where it hurts.

### Change
Added `maxnreg=128` variant of every config in `_configs_small()`, doubling the config set. The autotuner chooses between maxnreg=None (original) and maxnreg=128 (new) per shape. Wrapper updated to cache and pass maxnreg on the fast path.

### Results (run 20261204-112915-bench-e026)

| Metric | e024 (best) | e026 | Delta |
|--------|------------|------|-------|
| Geomean vs CUDA | 0.998x | 0.989x | -0.9% |
| Shapes above 1.0x | 16/28 | 14/28 | -2 |
| Worst shape | B1_D1536_L512_N16 0.818x | B1_D1536_L8192_N16 0.813x | |

### G3 Verdict
- (a) Geomean -0.9% vs best — regression. FAIL.
- (b) Not Pareto — multiple regressions. FAIL.

### Verdict: REJECTED

### Lesson
maxnreg=128 register cap regressed 0.9%. The doubled config set let the autotuner pick maxnreg=128 variants that changed the register allocator's codegen, hurting more shapes than the occupancy gain helped. The kernel is issue-bound (top stall = "selected" at 34%), not latency-bound; higher occupancy adds scheduling contention without improving instruction throughput. Register capping is counterproductive for issue-limited single-warp kernels on L4.

---

## e024-a10g — Port of e023+e024 to A10G (split kernel + EVEN_N)

**Target GPU:** NVIDIA A10G
**Kernel:** kernels/scan_v022.py
**Parent:** e017 (scan_v016.py, A10G best)
**Tags:** dstate, registers, autotune

### Hypothesis
Port the L4-developed split-kernel architecture (e023: separate kernels by dstate, e024: EVEN_N constexpr for small-N kernel) to A10G. The optimizations are architecture-independent (instruction elimination, codegen isolation), so they should transfer.

### Prediction
N>=32 shapes: +10-30% (scratch carry + EVEN_N, matching L4 gains). N=16 shapes: +3-8% (EVEN_N mask elimination, issue-bound on A10G too). Geomean: 1.034x to ~1.06-1.08x.

### Results

| Gate | Result | Run |
|------|--------|-----|
| G0 | PASS | probe job, code snapshot from main |
| G2 | PASS (28 shapes, 4 seeds) | 20261204-162156-check-e024-a10g |
| G1 | PASS (env_drift=false) | 20261204-162156-bench-e024-a10g |
| G3 | **1.070x geomean vs CUDA (+3.7% over e017)** | 20261204-162156-bench-e024-a10g |
| G6 | Referee: 1.069x geomean | 20261204-162156-bench-referee |

**G3 acceptance: G3(a)** — geomean improvement +3.7% (1.032x → 1.070x) exceeds 2% noise band.

#### Per-shape comparison (e024-a10g vs e017, all 27 shapes):

| Shape | e017 vs CUDA | e024-a10g vs CUDA | Delta vs e017 | Band |
|-------|-------------|-------------------|---------------|------|
| B1_D1536_L512_N16 | 0.9895x | 0.9701x | -2.0% | noise |
| B1_D1536_L2048_N16 | 1.0245x | 0.9563x | -6.7% | REGRESSED |
| B1_D1536_L8192_N16 | 1.1367x | 0.9957x | -12.4% | REGRESSED |
| B1_D2048_L512_N16 | 0.9158x | 0.9107x | -0.6% | noise |
| B1_D2048_L2048_N16 | 1.0114x | 1.0191x | +0.8% | noise |
| B1_D2048_L8192_N16 | 1.0904x | 1.0919x | +0.1% | noise |
| B1_D4096_L512_N16 | 1.0400x | 1.0404x | +0.0% | noise |
| B1_D4096_L2048_N16 | 1.1116x | 1.0732x | -3.5% | REGRESSED |
| B1_D4096_L8192_N16 | 1.1806x | 1.0963x | -7.1% | REGRESSED |
| B1_D5120_L512_N16 | 1.0003x | 1.0181x | +1.8% | noise |
| B1_D5120_L2048_N16 | 1.1562x | 1.1257x | -2.6% | REGRESSED |
| B1_D5120_L8192_N16 | 1.1886x | 1.1250x | -5.4% | REGRESSED |
| B8_D1536_L512_N16 | 1.0452x | 1.1182x | +7.0% | IMPROVED |
| B8_D1536_L2048_N16 | 1.1180x | 1.1129x | -0.5% | noise |
| B8_D1536_L8192_N16 | 1.1100x | 1.1465x | +3.3% | IMPROVED |
| B8_D2048_L512_N16 | 0.9539x | 1.0014x | +5.0% | IMPROVED |
| B8_D2048_L2048_N16 | 1.0890x | 1.0804x | -0.8% | noise |
| B8_D2048_L2048_N32 | 0.9422x | 1.2236x | +29.9% | IMPROVED |
| B8_D2048_L2048_N64 | 0.8295x | 1.1414x | +37.6% | IMPROVED |
| B8_D2048_L2048_N128 | 0.7056x | 1.1098x | +57.3% | IMPROVED |
| B8_D2048_L8192_N16 | 1.1241x | 1.1128x | -1.0% | noise |
| B8_D4096_L512_N16 | 1.0468x | 1.1295x | +7.9% | IMPROVED |
| B8_D4096_L2048_N16 | 1.0791x | 1.0858x | +0.6% | noise |
| B8_D4096_L8192_N16 | 1.1026x | 1.1341x | +2.9% | IMPROVED |
| B8_D5120_L512_N16 | 0.8746x | 0.9724x | +11.2% | IMPROVED |
| B8_D5120_L2048_N16 | 1.0509x | 1.0554x | +0.4% | noise |
| B8_D5120_L8192_N16 | 1.1127x | 1.0996x | -1.2% | noise |

**Geomean: 1.0697x** (27 shapes). **Referee: 1.0691x.** 22/27 above 1.0x.
Worst: B1_D2048_L512_N16 at 0.911x. Best: B8_D2048_L2048_N32 at 1.224x.

6 shapes regress beyond 2% noise band (B1_D1536_L2048 -6.7%, B1_D1536_L8192 -12.4%, B1_D4096_L2048 -3.5%, B1_D4096_L8192 -7.1%, B1_D5120_L2048 -2.6%, B1_D5120_L8192 -5.4%). 9 shapes improve beyond 2% noise. All N>=32 shapes improve dramatically (+30-57%).

### Verdict: ACCEPTED via G3(a) — NEW A10G BEST

### Lesson
Split kernel + EVEN_N transfers well from L4 to A10G. N>=32 gains are even larger on A10G (+30-57% vs +22-53% on L4), consistent with A10G's higher bandwidth making the instruction-count reduction more impactful. Some B1 N=16 shapes regress 3-12% — fresh autotuner on v022's small-N kernel picks different configs than v016 on A10G. These regressions are within the 6 B1 shapes; B8 shapes uniformly benefit. The B1 regressions are acceptable because geomean still improves +3.7% and the N>=32 gains are substantial. A10G now at 1.070x vs CUDA (was 1.034x).

## e027 — L4 diagnosis: profile comparison and thermal throttling

**Target GPU:** NVIDIA L4
**Kernel:** kernels/scan_v022.py (current L4 best)
**Parent:** e024
**Tags:** other

### Hypothesis
L4 (72W TDP) thermally throttles under sustained load. Kernel with more instructions per element loses proportionally more. Profile v022 and CUDA at N16 and N128 to characterize the instruction gap. Sample nvidia-smi during bench. Confirm within_CV definition.

### Profile comparison: B8_D2048_L2048_N16 on L4

| Metric | CUDA | Triton v022 |
|--------|------|-------------|
| Duration | 3.11 ms | 3.32 ms |
| SASS inst/elem | 17.1 | 23.8 |
| Regs/thread | 128 | 255 |
| Occupancy | 32.95% | 16.54% |
| SM Throughput | 54.76% | 67.59% |
| Mem Throughput (SOL) | 69.97% | 56.55% |
| DRAM BW | 115.5 GB/s | 87.8 GB/s |
| IPC (elapsed) | 2.189 | 2.703 |
| Top stall | long_scoreboard 23.4% | selected 34.4% |

CUDA is memory-bound (LSU pipe dominant, long_scoreboard top stall, 43% shared-memory bank conflicts). Triton is issue-bound (selected dominant, 2.7 IPC). Triton's higher IPC partially compensates for 39% more instructions.

**Top SASS opcode excess (Triton − CUDA) at N16:**

| Opcode | CUDA | Triton | Delta | Likely source (hypothesis, pending Idea #2 attribution) |
|--------|------|--------|-------|----------------------------------------------------------|
| FMUL | 3.70 | 6.19 | +2.49 | Redundant FP32 multiplies (discretization, exp2)? |
| SHF | 0.08 | 2.20 | +2.12 | BF16 unpack (bit shifts), same as CUDA's PRMT |
| FFMA | 3.83 | 5.88 | +2.05 | Scan combine function (more multiply-adds)? |
| SHFL | 0.75 | 2.12 | +1.37 | associative_scan inter-thread (vs CUDA's shared mem)? |
| FSEL | 0.25 | 1.52 | +1.27 | sel-matrix carry management in NB-blocked path? |
| FADD | 0.25 | 1.25 | +1.00 | Scan combine accumulation? |

CUDA uses PRMT (2.19) for bf16 packing vs Triton's SHF (2.20) — different encoding, same work. CUDA uses shared memory (LDS 0.48 + STS 0.29) for inter-warp communication; Triton uses SHFL (2.12) for intra-warp scan.

Largest actionable targets: FMUL +2.49, FFMA +2.05, FSEL +1.27 = 5.81 inst/elem. If eliminated, Triton drops from 23.8 to ~18.0, within 5% of CUDA's 17.1.

### Profile comparison: B8_D2048_L2048_N128 on L4

| Metric | CUDA | Triton v021 |
|--------|------|-------------|
| Duration | 20.78 ms | 20.20 ms |
| SASS inst/elem | 14.3 | 19.9 |
| Regs/thread | 128 | 255 |
| Occupancy | 33.17% | 16.56% |
| SM Throughput | 55.12% | 73.47% |
| Mem Throughput (SOL) | 75.09% | 66.03% |
| IPC (elapsed) | 2.205 | 2.939 |
| Top stall | long_scoreboard 22.4% | selected 37.2% |

Triton is **faster** at N128 on L4 (20.20 vs 20.78 ms) despite 39% more SASS instructions. CUDA's shared memory bank conflicts (43%) and lower IPC (2.21 vs 2.94) are the equalizer. The split kernel's EVEN_N + scratch-carry approach pays off for large N.

### Thermal throttling: nvidia-smi during bench

**Run:** 20261204-114723-bench-e027

| Metric | Value |
|--------|-------|
| TDP | 72 W |
| Boost clock | 2040 MHz |
| Idle temp | 39°C |
| Peak temp | 84°C |
| Median power (active) | 71 W (99% of TDP) |
| Median SM clock (active) | 1200 MHz (**59% of boost**) |
| Samples below 1200 MHz | 99/199 (50%) |
| Samples at boost (≥2000) | 12/199 (6%) |

**Severe clock throttling confirmed.** SM clock drops from 2040 MHz to as low as 705 MHz under sustained load. Temperature rises monotonically from 39°C to 84°C across the ~200s bench run.

**Impact on measurement:** bench.py uses ABAB interleaving, so within each shape both CUDA and Triton measure at the same throttled clock. Speedup ratios are valid. However, absolute times of different shapes vary because they're measured at different clocks (early shapes get ~2040 MHz, late shapes get ~800 MHz). This explains the high within_CV for some shapes in the L4 baseline.

**Impact on Triton vs CUDA:** At N=16, Triton is issue-bound (selected 34%) and CUDA is memory-bound (long_scoreboard 23%). Under reduced SM clocks, issue-bound kernels lose proportionally more throughput while memory bandwidth (memclk stays at 6251 MHz) is unaffected. ABAB interleaving means both impls measure at the same clock within each shape, so in-run speedup ratios are fair. However, the ratios are measured at a throttled clock (median 1200 MHz, 59% of boost), where issue-bound kernels are penalized more than memory-bound ones. Throttling likely explains part of why L4 speedup ratios trail A10G: Triton's instruction excess costs more at low SM clocks.

### within_CV definition

**Confirmed correct per ADR-010.** `cv_of_trial_medians()` in `run_baselines.py` computes per-trial medians (each = median of reps within that trial), then CV (stdev/median) of those medians. This is the CV of the 5 trial medians, not the CV over all reps.

### Verdict: INFO

### Findings
1. L4 thermal throttling is severe: median clock 59% of boost under sustained load. This does not invalidate speedup measurements (ABAB interleaving) but explains high within_CV. ncu locks clocks to base (`--clock-control base`); profiles ran at ~811 MHz (base), not boost. Bench median was 1200 MHz (throttled). v022 at B8_D2048_L2048_N16 measures 3.32 ms under ncu vs 2.45 ms in bench because ncu runs at the locked base clock (811 MHz), well below even the throttled bench clock (1200 MHz). ncu durations must not be compared to bench times; use instruction counts and pipe ratios instead.
2. Triton has 39% more SASS instructions than CUDA at both N=16 and N=128. Top excess at N=16: FMUL +2.49, FFMA +2.05, FSEL +1.27. These are actionable via instruction attribution (Idea #2).
3. Triton beats CUDA at N=128 on L4 despite more instructions, thanks to higher IPC and avoiding CUDA's shared-memory bank conflicts.
4. within_CV definition is correct (CV of trial medians).
5. ncu profiles on L4 run at the locked base clock (~811 MHz, `--clock-control base` default), not boost. Bench measures at 700-2040 MHz (sustained load, median 1200 MHz). Compare instruction counts and pipe utilization ratios across profiles, never ncu durations vs bench times.

## e028 — Log2-domain softplus fusion (Idea #2 fix)

**Target GPU:** NVIDIA L4
**Parent:** e024 (scan_v022.py)
**Kernel:** scan_v025.py

### Evidence
Source-level SASS attribution from e024 profile (B8_D2048_L2048_N16, L4):
- Triton FMUL: 6.19/elem vs CUDA 3.70/elem = +2.49 excess
- SASS shows `FMUL Rn, Rn, 1.4427` (LOG2E) in the N-inner loop deltaA computation
- Chain: softplus computes `log2(1+exp2(x*LOG2E)) * LN2`, then deltaA does `exp2(A * delta * LOG2E)`
- Since LN2*LOG2E=1.0, the round-trip wastes 1 FMUL per [NB, BLOCK_L] element
- Compiler cannot cancel: delta is live for deltaBu in natural-log domain

### Prediction
FMUL drops by ~1.0/elem, total inst/elem ~22.8, timing +3-5% on L4.

### Change
Keep softplus in log2 domain: `log2_sp = tl.where(x<=20, log2(1+exp2(x*LOG2E)), x*LOG2E)`.
deltaA = exp2(A * log2_sp) directly — no * LOG2E.
deltaBu uses delta_sp = log2_sp * LN2 (needs natural log domain).
Applied to all 6 code paths (small-N + large-N, NB==BLOCK_N + NB-blocked, main + remainder).

### Results (run 20261204-130154-bench-e028)
- Geomean: 1.010x vs CUDA (+1.3% over e024 best 0.998x)
- 16/28 shapes above 1.0x (was 16)
- Best: B8_D2048_L2048_N16 at 1.192x, Worst: B1_D1536_L8192_N16 at 0.794x

### G3 acceptance: (b) Pareto
- 7 shapes improve beyond per-shape noise band
- 0 shapes regress beyond per-shape noise band
- Geomean does not decrease (1.010x > 0.998x)

### Profile (run 20261204-130944-profile-e028, B8_D2048_L2048_N16)
| Metric | v022 | v025 | Delta |
|--------|------|------|-------|
| FMUL/elem | 6.19 | 5.29 | -0.90 |
| FFMA/elem | 5.88 | 5.88 | 0.00 |
| Total inst/elem | 23.8 | 23.0 | -0.8 |
| SM% | 67.6% | 63.7% | -3.9% |
| Regs (compiled) | 76 | 78 | +2 |

### Verdict: ACCEPTED via G3(b)

### Lesson
Log2-domain fusion is the first successful arithmetic restructuring (e006/e016/e025 all rejected). Key difference: not CSE (compiler already does that) but cross-domain constant cancellation (LN2*LOG2E=1.0) the compiler cannot see. Removes 0.90 FMUL/elem of the 2.49 excess. Remaining FMUL excess ~1.59: from associative_scan combine function and other broadcast multiplies. New L4 best.

## e029 — 2D carry with row-masked gather/scatter

**Target GPU:** NVIDIA L4
**Kernel:** kernels/scan_v026.py
**Parent:** e028 (scan_v025.py)
**Tags:** registers, layout

### Hypothesis
Eliminate sel-matrix carry gather/scatter in NB-blocked path of small-N kernel. Replace single h_carry[BLOCK_N] with a 2D carry tensor [NUM_N_BLOCKS, NB] indexed by constexpr row. Since NUM_N_BLOCKS is constexpr, inner loop unrolls and each carry row is a distinct register tensor. Eliminates ~1.1 FSEL/elem + ~1.0 FADD/elem from one-hot sel matrices and reductions.

### Prior related
- e020: global scratch buffer carry (rejected, load/store latency hurt N=16)
- e021: conditional scratch buffer BLOCK_N>=32 (rejected, only 3 shapes benefit)

### Prediction
+5-8% on NB-blocked shapes. FSEL 1.63 to ~0.3/elem. FADD 1.25 to ~0.75/elem. Total inst/elem 23.0 to ~21.0. Geomean +2-4%.

### Implementation
Replace [NB, BLOCK_N] sel-matrix one-hot pattern with [NUM_N_BLOCKS, NB] 2D carry tensor. Gather: `h_carry_2d[nb_idx, :]`. Scatter: `h_carry_2d = tl.where(row_mask, new_carry, h_carry_2d)`. Triton JIT does not support Python lists of tensors; 2D tensor with constexpr row indexing is the viable alternative.

### Results (run 20261204-142944-bench-e029)
- Geomean: 1.050x vs CUDA (+4.6% over e028 best 1.010x)
- 19/28 shapes above 1.0x (was 16)
- Best: B8_D2048_L8192_N16 at 1.227x, Worst: B1_D1536_L512_N16 at 0.820x
- 6 shapes improved beyond per-shape noise band, 3 regressed

### G3 acceptance: (a) Geomean improvement
- Geomean +5.1% over e028 (1.050x vs 1.000x), exceeds 2% threshold
- 6 shapes improve beyond per-shape noise band, 3 regress (not Pareto-clean, so G3(b) does not apply)

### Profile (run 20261204-143627-profile-e029, B8_D2048_L2048_N16)
| Metric | v025 | v026 | Delta |
|--------|------|------|-------|
| FSEL/elem | 1.63 | 1.45 | -0.18 |
| FADD/elem | 1.25 | 0.97 | -0.28 |
| SHFL/elem | 2.12 | 1.97 | -0.15 |
| Total inst/elem | 23.0 | 22.0 | -1.0 |
| IPC | 2.58 | 2.80 | +0.22 |
| Regs (compiled) | 78 | 78 | 0 |

### Verdict: ACCEPTED via G3(a)

### G6 Referee (run 20261205-043742-bench-referee-e029, L4)
- check.py --best: PASSED (run 20261205-042944-check-referee-e029)
- Geomean: 1.060x vs CUDA (original 1.050x, +0.9% — within L4 noise)
- 20/28 above 1.0x (was 19). No shape regresses beyond noise band.
- Worst: B1_D1536_L512_N16 at 0.844x, Best: B8_D2048_L2048_N16 at 1.236x
- Verdict: CONFIRMED. e029 L4 referee passed.

### Lesson
2D carry tensor with row-masked gather/scatter saves ~1.0 inst/elem. IPC jumps from 2.58 to 2.80, suggesting better instruction-level parallelism from simpler carry ops. FSEL reduction smaller than predicted (0.18 vs ~1.3) — compiler still uses FSEL for other purposes. FADD savings (0.28/elem) match removal of one-hot reductions. New L4 best at 1.050x.

## e029-a10g — Port 2D carry + log2 fusion to A10G

**Target GPU:** NVIDIA A10G
**Kernel:** kernels/scan_v026.py (same file as L4 e029)
**Parent:** e024-a10g (scan_v022.py)
**Source:** e029 (L4), e028 (L4)
**Tags:** registers, layout, fusion

### Hypothesis
Port e028 (log2-domain softplus fusion) + e029 (2D carry tensor) from L4 to A10G. Architecture-independent instruction elimination. scan_v026.py includes both changes.

### Prior related
- e029: accepted on L4 (1.050x, +4.6%)
- e028: accepted on L4 (1.010x, +1.3%)
- e024-a10g: current A10G best (1.070x)

### Prediction
N=16: +3-8% from log2 fusion + 2D carry. Geomean: 1.070x to ~1.10-1.13x.

### Results (run 20261204-194136-bench-e029-a10g)
- Geomean: 1.091x vs CUDA (+2.0% over e024-a10g at 1.070x)
- 26/28 shapes above 1.0x (was 22)
- Best: B8_D4096_L512_N16 at 1.255x, Worst: B1_D2048_L512_N16 at 0.921x
- 11 shapes improved beyond per-shape noise, 5 regressed

### G3 acceptance: (a) Geomean
- Geomean ratio 1.0206 exceeds 2.0% global noise band

### Profile (run 20261204-194733-profile-e029-a10g, B8_D2048_L2048_N16)
Different mechanism than L4. Autotuner picked NB=16/BL=64 (vs L4's NB=4/BL=512).

| Metric | v022 (e024-a10g) | v026 (e029-a10g) | Delta |
|--------|-------------------|-------------------|-------|
| Regs/thread | 255 | 127 | -128 |
| Occupancy | 16.4% | 32.3% | +15.9pp |
| FSEL/elem | 3.52 | 2.06 | -1.46 |
| SEL/elem | 1.08 | 0.00 | -1.08 |
| Thread inst/elem | 27.5 | 34.3 | +6.8 |
| SM Throughput | 65.4% | 77.8% | +12.4pp |

Instruction count rose due to different config path, but register reduction enabled 2x occupancy. Occupancy gain dominates.

### Verdict: ACCEPTED via G3(a)

### Lesson
Port succeeds with different mechanism: on A10G, autotuner exploits the lower register pressure from v026 to pick a config (NB=16/BL=64, 127 regs) that doubles occupancy vs v022 (255 regs). L4 saw instruction reduction at same occupancy; A10G sees occupancy gain with more instructions. Both produce wall-time speedup. 5 B8 shapes regress 2-4% from autotuner divergence. New A10G best at 1.091x.

## e030 — maxnreg sweep for BL=512 small-N configs

**Target GPU:** NVIDIA A10G
**Kernel:** kernels/scan_v027.py
**Parent:** e029-a10g (scan_v026.py)
**Tags:** registers, autotune, launch_config

### Hypothesis
On A10G, autotuner picks NB=16/BL=64 (127 regs, 32.3% occ, 31.8 inst/elem) over BL=512 (255 regs, 16.5% occ, 22.0 inst/elem). Adding maxnreg={128, 168} to BL=512 configs should raise occupancy to ~33% while keeping ~22 inst/elem. Same occupancy but 30% fewer instructions.

### Prior
e026 (maxnreg=128 on L4): rejected, issue-bound. Diff: A10G is latency-bound (long_scoreboard 25.3%); maxnreg only on BL=512; v026 kernel.

### Prediction
N=16 shapes +5-10% from fewer instructions at comparable occupancy. Geomean 1.091x to ~1.12-1.15x.

### Results

| Gate | Result | Run |
|------|--------|-----|
| G0 | PASS | Only kernels/ and results/ changed |
| G2 | PASS (28 shapes, 4 seeds) | 20261204-201338-check-e030 |
| G1 | PASS (env_drift=false) | 20261204-202653-bench-e030 |
| G3 | FAIL: geomean 1.087x vs best 1.091x (-0.37%) | 20261204-202653-bench-e030 |

### Verdict: REJECTED

### Lesson
maxnreg={128,168} on BL=512 did not help on A10G. Autotuner did not prefer maxnreg variants over NB=16/BL=64 (which already has 33% occupancy at 127 regs). The BL=512 path's instruction savings (~22 vs ~32 inst/elem) are offset by its higher per-element memory traffic or different IPC characteristics. Combined with e026 (L4 rejection), register capping is counterproductive for this kernel on both architectures. Remove from ideas queue.

## e031 — Branchless softplus to eliminate FSETP+FSEL

**Target GPU:** NVIDIA A10G  
**Parent:** e029-a10g (scan_v026.py, 1.091x geomean)  
**Kernel:** scan_v028.py  
**Ideas queue:** #2 (instruction attribution at N=16)

### Evidence
- e029-a10g profile (A10G, B8_D2048_L2048_N16): 31.8 inst/elem. FSEL 2.06/elem, FSETP 1.0/elem.
- Softplus `tl.where(delta<=20, log2(1+exp2(x)), x)` contributes ~1 FSETP + ~1 FSEL from the conditional branch.
- Identity: `log2(1+exp2(x)) = max(x,0) + log2(1+exp2(-|x|))`. Since exp2(-|x|) <= 1, no overflow.

### Prediction
FSEL -1.0/elem, FSETP -1.0/elem. Net -1 to -2 inst/elem. +3-6% on N=16 issue-bound shapes.

### Change
Replaced all 8 `tl.where` softplus sites with branchless `max(x,0) + log2(1+exp2(-abs(x)))`.

### Results

| Shape | e031 vs CUDA | best vs CUDA | vs best |
|---|---|---|---|
| Geomean (28 shapes) | 1.0918x | 1.091x | 1.0001x |
| Worst: B1_D2048_L512_N16 | 0.932x | 0.921x | 1.012x |
| B1_D1536_L8192_N16 | 1.047x | 1.080x | 0.970x (REGRESS) |
| B1_D4096_L8192_N16 | 1.093x | 1.124x | 0.972x (REGRESS) |
| B8_D2048_L2048_N32 | 1.251x | 1.172x | 1.067x (IMPROVE) |
| Shapes above 1.0x | 26/28 | 26/28 | |

### Gates

| Gate | Result | run_id |
|---|---|---|
| G0 | PASS (diff: kernels/scan_v028.py + results only) | — |
| G2 | PASS (28 shapes, 4 seeds) | 20261204-204816-check-e031 |
| G1 | PASS (env_drift=false) | 20261204-210009-bench-e031 |
| G3 | FAIL: geomean tied (1.0001x), 2 regressions beyond 2% band | 20261204-210009-bench-e031 |

### Verdict: REJECTED

### Lesson
Branchless softplus (max+log2(1+exp2(-|x|))) does not help on A10G. Triton generates equivalent or more instructions for abs+max+correction vs FSETP+FSEL. The `tl.where` on a scalar-broadcast [BLOCK_L] value is already cheap. Two B1 L=8192 shapes regressed ~3% (likely autotuner divergence). N=32 improved +6.7% (large-N kernel) but insufficient for Pareto due to N=16 regressions. Softplus branch elimination is not a productive direction. The remaining FSEL ~1.0/elem likely comes from `tl.sigmoid`, which cannot be eliminated. Focus instruction reduction on the scan combine (FMUL+FFMA per step) or the SHFL pattern instead.

---

## e032 — 2D register carry for large-N kernel (N=32/64)

**Target GPU:** NVIDIA A10G
**Parent:** e029-a10g (scan_v026.py)
**Kernel:** scan_v029.py
**Idea:** #8 (Large-N kernel: 2D register carry for N=32 and N=64)

### Evidence
e029 successfully replaced sel-matrix carry with 2D register carry in the small-N kernel, saving ~1.0 inst/elem on L4. The large-N kernel still uses scratch buffer carry for its NB<BLOCK_N path. Hypothesis: scratch buffer load/store adds latency per N-block per chunk that register carry avoids.

### Prior related
- e029 (accepted, L4): 2D register carry on small-N kernel, +4.6%
- e029-a10g (accepted, A10G): port of e029 to A10G, +2.0%
- e020/e021 (rejected, A10G): scratch buffer carry on unified kernel, hurt N=16

### Diff vs prior
e029 applied 2D register carry to the small-N kernel only. e032 applies the same technique to the large-N kernel for N=32/64, controlled by a constexpr `USE_REG_CARRY` config kwarg. N=128 pruned from register carry (too many registers for h_carry_2d). The autotuner picks between scratch and register carry independently per shape.

### Prediction
N=32 +2-5%, N=64 +1-3%, N=128 unchanged, N=16 unchanged. Geomean +0.2-0.5%.

### Results

| Shape | best (v026) | e032 (v029) | delta |
|-------|-------------|-------------|-------|
| B8_D2048_L2048_N32 | 1.172x | 1.176x | +0.3% |
| B8_D2048_L2048_N64 | 1.159x | 1.157x | -0.2% |
| B8_D2048_L2048_N128 | 1.130x | 1.130x | 0.0% |
| Geomean (all 28) | 1.0917x | 1.0918x | +0.00% |

| Gate | Result | run_id |
|------|--------|--------|
| G0 | PASS: only kernels/scan_v029.py added | — |
| G1+G2 | PASS: all shapes correct, env_drift=false | 20261204-213043-check-e032 |
| G3 | FAIL: geomean tied (+0.00%), 0 shapes beyond noise band | 20261204-214422-bench-e032 |

### Verdict: REJECTED

### Lesson
USE_REG_CARRY constexpr in the large-N kernel had zero effect. The autotuner did not prefer register carry over scratch carry for N=32 or N=64. The scratch buffer is L1-resident (each program's BLOCK_N floats fit in a single cache line), so load/store latency is negligible. The 2D register carry adds h_carry_2d[NUM_N_BLOCKS, NB] tensor overhead (row-masked gather/scatter) that offsets any memory savings. Combined with e029's small-N results: register carry helps when replacing expensive sel-matrix patterns (FSEL/FADD savings), but not when replacing cheap L1 scratch access. The large-N kernel's carry mechanism is not a bottleneck.

## e033 — Load pipelining via num_stages=2

**Target GPU:** NVIDIA A10G
**Parent:** e029-a10g (scan_v026.py)
**Kernel:** scan_v030.py

### Evidence
A10G profile of scan_v026 at B8_D2048_L2048_N16 (run 20261204-194733-profile-e029-a10g): 31.8 thread inst/elem, 32.3% occupancy, top stalls: not_selected 25.9%, long_scoreboard 25.3%. The long_scoreboard suggests memory latency not fully hidden.

### Prediction
num_stages=2 enables Triton's load pipelining: prefetch next chunk's data while computing current chunk's scan. Expected 2-5% geomean improvement on memory-bound shapes.

### Change
Config-only: doubled config space by adding num_stages=2 variants to all small-N and large-N configs. Kernel math identical to scan_v026.

### Results (run 20261204-223349-bench-e033)
- Geomean: 1.0873x vs CUDA (best: 1.0917x)
- 26/28 shapes above 1.0x
- 0 shapes improved beyond 2% noise band
- 0 shapes regressed beyond 2% noise band
- Autotuner never selected num_stages=2 for any shape

### Verdict: REJECTED

### Lesson
Triton load pipelining (num_stages>1) does not help this scan kernel. The scan loop body has sufficient computation (softplus + discretization + associative_scan + carry + output) to naturally overlap loads with compute at num_stages=1. The long_scoreboard stalls are from inter-chunk carry dependencies (h_carry feeds back), not from insufficient load prefetching. num_stages=2 adds shared memory and register pressure for double-buffering with no latency-hiding benefit. Dead end for the scan pattern.

## e034 — Broadcast strength reduction on deltaBu

**Target GPU:** NVIDIA A10G
**Parent:** e029-a10g (scan_v026.py)
**Kernel:** scan_v031.py
**Ideas queue:** #6 (attribution round 2, A10G)

### Evidence
A10G profile of v026 at B8_D2048_L2048_N16 (run 20261204-194733-profile-e029-a10g):
- 34.3 thread inst/elem vs CUDA 19.1 (80% excess)
- FMUL 6.25/elem, FFMA 7.75/elem — 40.8% of total instructions
- Config: NB=16, BL=64, 127 regs, 32.3% occupancy

deltaBu computation: `delta_sp[None,:] * B_chunk * u_chunk[None,:]` does two [N,BL] broadcast multiplies. `delta_sp` and `u_chunk` are both [BL] vectors — their product can be precomputed as a [BL] element-wise multiply, reducing to one [N,BL] broadcast. The compiler preserves broadcast evaluation order and cannot perform this associativity-based strength reduction.

### Prediction
- FMUL/elem drops from 6.25 to ~5.75 (-0.5)
- +1-2% geomean from instruction reduction

### Change
In all 8 deltaBu computation sites (both kernels, main + remainder):
```python
# Before: deltaBu = delta_sp[None, :] * B_chunk * u_chunk[None, :]
# After:
sp_u = delta_sp * u_chunk  # [BL] element-wise: saves one [N,BL] FMUL
deltaBu = sp_u[None, :] * B_chunk
```

### Results (run 20261204-233148-bench-e034)
- Geomean: 1.1149x vs CUDA (best was 1.0917x, ratio 1.0212x)
- 26/28 shapes above 1.0x
- 14 shapes improved beyond 2% noise band
- 2 shapes regressed beyond 2% noise band (B1_D2048_L2048 -2.7%, B1_D2048_L8192 -2.3%)
- env_drift: false

### Profile (run 20261204-233755-profile-e034, B8_D2048_L2048_N16)
- **Autotuner shifted config: BL=64 → BL=128** (NB=16 unchanged)
- Registers: 127 → 254, Occupancy: 32.3% → 16.4%
- FMUL: 6.25 → 4.31/elem (-31%)
- Total inst/elem: 34.3 → 28.0 (-18.4%)
- Duration: 1.76 ms → 1.74 ms (-1.1% at this shape)
- Top stall: selected 33.3% (was not_selected 25.9%)

### Mechanism
Direct: strength reduction saves 0.5 FMUL/elem at BL=64. Indirect: fewer FMULs in the instruction mix made BL=128 competitive — the autotuner switched, gaining better scan amortization (8/128 = 0.0625 combines/elem vs 6/64 = 0.09375). Net 18.4% fewer instructions. The kernel shifted from latency-limited (not_selected) to issue-limited (selected).

### Verdict: ACCEPTED via G3(a)
Geomean +2.12% over current A10G best, exceeds 2% global noise band. New A10G best.

### Lesson
Broadcast strength reduction across [1,L]*[N,L]*[1,L] is invisible to Triton's compiler but can tip the autotuner to a better config. The direct 0.5 FMUL/elem saving was amplified 4x by the BL=64→BL=128 config shift. Same class of optimization as e028 (algebraic identity the compiler can't see).

## e035 — Multi-warp configs for NB==BLOCK_N path

**Target GPU:** NVIDIA A10G
**Parent:** e034 (scan_v031.py)
**Kernel:** scan_v032.py

### Evidence
e034 profile at B8_D2048_L2048_N16: 254 regs, 16.35% occupancy, 4.9-way shared memory bank conflicts (est. 10.54% speedup), uncoalesced shared access (est. 15.92% speedup). NB==BLOCK_N configs only had num_warps=1. With num_warps=2, 64 threads handle 2 L positions each (vs 4), potentially reducing registers per thread and changing shared memory access patterns.

### Prediction
- If autotuner picks num_warps=2: occupancy doubles to ~33%, ~1-3% geomean improvement
- If not picked: 0% change
- ncu: reduced bank conflicts, lower regs/thread

### Change
In `_configs_small()`, added `num_warps=2` for NB==BLOCK_N configs with BL>=32 (need at least 1 element per thread across 64 threads). Kernel code unchanged.

### Results (run 20261205-002835-bench-e035)
- Geomean: 1.1123x vs CUDA (best was 1.1149x, ratio 0.9977x → -0.23%)
- 25/28 shapes above 1.0x (was 26)
- Worst: B1_D2048_L512_N16 at 0.9198x (was 0.9455x in e034)
- Best: B8_D4096_L512_N16 at 1.2728x (unchanged)
- env_drift: false

### Verdict: REJECTED
G3 failed: geomean decreased by 0.23% (within noise). Neither criterion (a) nor (b) met. Autotuner did not prefer num_warps=2 for the NB==BLOCK_N path. The register savings from more threads were likely offset by inter-warp synchronization overhead in the scan.

### Lesson
Adding num_warps=2 to NB==BLOCK_N configs does not help on A10G. Unlike maxnreg (e030), which caps registers with the same thread count, num_warps=2 changes the parallelism model. Neither approach improves performance: the autotuner already found the optimal (num_warps=1, BL=128) configuration. The kernel is issue-bound (selected stall), not latency-bound, so higher occupancy doesn't help. e001's conclusion (num_warps>1 hurts for small-N scan) extends to the chunked scan despite having BL work items.

## e036 — 1D scan per N-state to eliminate shared memory bank conflicts

**Target GPU:** NVIDIA A10G
**Parent:** e034 (scan_v031.py, 1.1149x)

### Evidence
e034 profile at B8_D2048_L2048_N16: 4.9-way shared memory bank conflicts (est. 10.54% speedup), 16% uncoalesced shared accesses (est. 15.92% speedup), SHFL 1.88/elem. All from 2D `tl.associative_scan` on [N=16, BL=128] axis=1 using shared memory with stride-16 bank conflicts.

### Prediction
- Replace 2D scan [N,BL] axis=1 with N independent 1D scans [BL] axis=0
- 1D scans use warp shuffles only, no shared memory
- Expected: SHFL 1.88 to ~0.08/elem, bank conflicts eliminated, inst/elem 28.0 to ~23-24
- Timing: +5-15% geomean

### Change
In NB==BLOCK_N path of `_selective_scan_fwd_small`: replaced single `tl.associative_scan((deltaA, deltaBu), axis=1)` on [BLOCK_N, BLOCK_L] with a `for _n in range(BLOCK_N)` loop doing 1D `tl.associative_scan((dA, dBu), axis=0)` on [BLOCK_L]. Load B/C row-by-row per N iteration. Carry management via constexpr-indexed extraction (`n_eq = (n_idx == _n).to(tl.float32); h_n = tl.sum(h_carry * n_eq)`). Same change in remainder chunk.

### Results (run 20261205-010324-bench-e036)
- Geomean: 1.1082x vs CUDA (best was 1.1149x, ratio 0.9940x → -0.60%)
- 26/28 shapes above 1.0x (same as e034)
- Worst: B1_D2048_L512_N16 at 0.9449x
- Best: B8_D4096_L512_N16 at 1.2740x
- env_drift: false

### Verdict: REJECTED
G3 failed: geomean decreased by 0.60% (within noise). Neither criterion (a) nor (b) met. The 1D scan per N-state did not eliminate shared memory overhead as expected.

### Lesson
Splitting 2D associative_scan [N,BL] into N×1D scans [BL] does not help on A10G. Likely causes: (1) Triton may still use shared memory for 1D scans when the tensor exceeds warp size (128 > 32), (2) carry management overhead from constexpr-indexed where operations (~0.5 FSEL/elem per N) added back any instruction savings, (3) 16x code bloat from unrolled N-loop may hurt instruction cache. The autotuner picked the same configs (BL=128, NB=16), confirming no structural change in behavior. The shared memory bank conflicts may be less impactful than ncu estimates suggest for this issue-bound kernel.

## e037 — Wrapper launch path optimization

**Target GPU:** NVIDIA A10G
**Parent:** e034 (scan_v031.py)
**Kernel:** scan_v034.py
**Idea:** #8 (wrapper launch path)

### Evidence
host_overhead.py shows Triton pre-launch 59.8 us on B1_D2048_L512_N16 vs CUDA 50.8 us. The 9 us gap swings the smallest shapes from kernel-level wins (Triton 52.8 vs CUDA 54.7) to bench-level losses.

CUDA SASS comparison (A10G, B8_D2048_L2048_N16, run 20261205-014129-profile-cuda-a10g-ref):
Top instruction excess: FFMA +3.36, FSEL +1.72, FADD +1.37, SHFL +1.13, IADD3 +0.64, FMUL +0.61.
Total: 25.9 vs CUDA 17.1 inst/elem (+8.8 excess).

### Prediction
~5-10 us pre-launch savings from removing asserts, caching shape constants, using torch.empty. No kernel-level ncu changes.

### Change
Wrapper-only: (1) removed 6 separate assert calls, (2) cached BLOCK_N/grid/EVEN_N/use_large in shape dict, (3) torch.empty instead of empty_like, (4) unified config cache.

### Results (run_id: 20261205-024148-bench-e037)
- Geomean: 1.1148x vs CUDA (best: 1.1149x, ratio 0.9999x)
- 25/27 shapes above 1.0x
- Worst: B1_D2048_L512_N16 at 0.936x
- env_drift: false
- Per-shape delta vs e034: all within ±2%, mostly ±0.5%

### Verdict: REJECTED
G3 failed: geomean unchanged (0.9999x of best). No shape improved beyond noise band.

### Lesson
Wrapper Python overhead (asserts, dict construction, empty_like) is negligible vs Triton JIT dispatch and CUDA allocation overhead. The 9 us pre-launch gap vs CUDA on small shapes is in Triton's internal argument packing, not the user-visible wrapper code. Fixing it would require Triton compiler changes or directly calling the CompiledKernel.run() method (bypassing Python dispatch entirely). Ideas queue #8 is now a dead end for the wrapper-code approach.

## e038 — FFMA fusion of delta+dbias+LOG2E (A10G)

**Target GPU:** NVIDIA A10G
**Kernel:** kernels/scan_v035.py
**Parent:** e034

### Verdict: ABANDONED (superseded by e043)
Session cut off before any gates ran. Same hypothesis tested as e043 on L4, which showed the compiler already handles this fusion pattern.

---

## e039 — Port e034 (broadcast strength reduction) to L4

**Target GPU:** NVIDIA L4
**Kernel:** kernels/scan_v031.py (same file as A10G e034)
**Parent:** e029 (scan_v026.py, L4 best)
**Source:** e034 (A10G), accepted via G3(a), 1.115x
**Tags:** fusion, other

### Hypothesis
Port e034 broadcast strength reduction to L4. Precompute delta_sp*u before broadcast multiply with B, saving N FMUL/elem.

### Prior related
- e034: accepted on A10G (1.115x, +2.12% over e029-a10g)

### Prediction
L4 uses BL=512 (not 64 like A10G), so FMUL savings per element smaller. Predict +1-3% over L4 best (1.050x).

### Results (run 20261205-045651-bench-e039)
- Geomean: 1.063x vs CUDA (best: 1.050x, ratio 1.007x)
- 18/28 above 1.0x (was 19)
- Worst: B1_D1536_L512_N16 at 0.847x
- env_drift: false
- Per-shape vs e029: 7 improved beyond noise band, 1 regressed (B8_D1536_L2048_N16 -5.0% vs 3.3% band)

### G3 verdict
- G3(a): geomean +0.68%, below 2% noise band. FAIL.
- G3(b): 1 shape regresses beyond per-shape band. Not Pareto-clean. FAIL.

### Verdict: REJECTED

### Lesson
Broadcast strength reduction (e034) does not transfer to L4. L4 autotuner picks BL=512 where the FMUL savings from precomputing delta_sp*u is already well amortized (N/BL = 16/512 = 0.03 FMUL saved per element, negligible). On A10G with BL=64, the savings are 10x larger (16/64 = 0.25). Architecture-specific finding: BL choice determines whether this optimization matters.

## e040 — Broadcast strength reduction + boolean carry extraction (L4)

**Target GPU:** NVIDIA L4
**Parent:** e029 (scan_v026.py, 1.050x)
**Kernel:** scan_v036.py
**Hypothesis:** Two combined changes: (1) precompute sp_u = delta_sp * u_chunk to eliminate one broadcast FMUL, (2) replace float-mask carry extraction `tl.sum(h_all * last_mask_float, axis=1)` with boolean-mask `tl.sum(tl.where(is_last_bool, h_all, 0.0), axis=1)` to help compiler recognize one-hot pattern.

### Attribution analysis
Per-opcode excess vs CUDA at B8_D2048_L2048_N16 (run 20261204-143627-profile-e029):
- FFMA: +2.05 (5.88 vs 3.83)
- FMUL: +1.60 (5.30 vs 3.70)
- SHFL: +1.22 (1.97 vs 0.75)
- FSEL: +1.20 (1.45 vs 0.25)
- SHF: +2.13 (bf16 unpack, skip)

Main excess from associative scan overhead (combine function 2 ops vs CUDA's 1 FFMA sequential recurrence) and carry extraction via mask*sum.

### Predicted effect
FMUL -0.9/elem from strength reduction. Potentially additional savings from boolean mask compiler optimization. Total: 21.0 to 19.1 inst/elem.

### Results (run 20261205-055413-bench-e040)
- Geomean: **1.099x** vs CUDA (best was 1.050x, ratio **1.047x** = +4.67%)
- 22/28 shapes above 1.0x (was 19)
- Worst: B1_D1536_L8192_N16 at 0.869x
- Best: B8_D5120_L2048_N16 at 1.270x
- env_drift: false

### Profile (run 20261205-060124-profile-e040, B8_D2048_L2048_N16)
- inst/elem: **20.4** (was 22.0, **-7.3%**)
- FMUL: 4.19 (was 5.30, **-1.11**)
- FFMA: 5.00 (was 5.88, **-0.88**)
- FSEL: 1.63 (was 1.45, +0.18)
- SHFL: 1.97 (unchanged)
- Compiled regs: 74 (was 78), zero spills
- SM Throughput: 62.74% (was 69.22%)
- IPC: 2.545 (was 2.801)
- SOL bottleneck changed from "compute" to "balanced"

### G3 verdict
G3(a): geomean +4.67%, exceeds 2% noise band. **PASS.**

### Verdict: ACCEPTED via G3(a). New L4 best.

### Lesson
Combined broadcast strength reduction + boolean carry mask reduces inst/elem from 22.0 to 20.4 (-7.3%). Key finding: boolean `tl.where` on a one-hot mask is NOT equivalent to float multiply for the Triton compiler — it triggers a different code-gen path that eliminates ~0.88 FFMA/elem beyond the expected FMUL savings. This explains why e039 (strength reduction alone, +0.68%) was within noise but adding the boolean mask pushed it to +4.67%. The compiler recognizes `tl.where(constexpr_bool, tensor, 0.0)` as a conditional select, avoiding the full tensor multiply+reduce that the float mask generates.

## e041 — Reduce-based carry extraction

**Target GPU:** NVIDIA L4
**Parent:** e040 (scan_v036.py)
**Kernel:** scan_v037.py
**Idea queue:** #1 (attribution round 2 — fix biggest non-SHF excess source)

### Attribution analysis (L4 e040 vs CUDA)
Per-opcode excess (thread inst/element):
- SHF +2.15 (bf16 unpack, skip)
- FSEL +1.38 (scan lane masking + carry extraction)
- SHFL +1.22 (scan warp shuffles)
- FFMA +1.17 (scan combine + propagation)
- FADD +0.78 (carry extraction sum + y_acc reduction)
Total: 20.4 Triton vs 17.1 CUDA = 3.3 excess.

Biggest actionable source: carry extraction via `tl.sum(tl.where(is_last, h_all, 0.0), axis=1)` on [NB, BL] tensor generates FSEL + FADD excess.

### Hypothesis
Replace FSEL+FADD-heavy carry extraction with `tl.reduce((deltaA, deltaBu), axis=1, combine_fn=_scan_combine)` to compute the scan aggregate directly. The reduce produces the same carry value (agg_a * h_prev + agg_b = h_all[:, -1]) without BL-wide masking.

### Result
**G0:** PASS (manifest, diff only kernels/).
**G2:** FAIL (incorrect). 96 of 112 shape×seed checks failed. Errors: normalized_err 0.1–0.5 (tolerance ~0.005). Mean_ratio ~0.05–0.10 (output 5–10% of correct).

**Failure pattern:** B=8 L=512 (1 chunk, no inter-chunk carry) passes. All multi-chunk sequences fail. The carry values are severely wrong.

**Root cause:** `tl.reduce` in Triton 3.2 does not correctly support multi-value (tuple) combine functions. It compiles and runs without error, but the reduction produces incorrect aggregates for the second (and possibly first) tuple component. Only `tl.associative_scan` supports tuple combine; `tl.reduce` likely only handles single-tensor reduction.

### Verdict: INCORRECT

### Lesson
`tl.reduce` with tuple inputs (multi-value combine function) silently produces wrong results in Triton 3.2. It compiles without error but the reduction tree doesn't correctly propagate both components. The carry extraction via `tl.where+tl.sum` remains the only viable pattern in current Triton for extracting a specific column from a register tensor. Carry extraction accounts for ~1.1 inst/elem of the 3.3 gap vs CUDA, but cannot be optimized without lower-level primitives (e.g., warp shuffle intrinsics).

## e042 — Scratch carry for small-N NB-blocked path

**Target GPU:** NVIDIA L4
**Parent:** e040 (scan_v036.py, geomean 1.099x)
**Kernel:** scan_v038.py

### Evidence
e040 L4 attribution shows carry extraction + 2D gather/scatter costs ~1.1 inst/elem. 2D row-masked carry cost scales with NUM_N_BLOCKS, penalizing small NB values. Scratch carry (L1 load/store) has flat cost.

### Prediction
If autotuner picks NB=2: regs ~128, occupancy ~32% (2x current). Net +3-5%. If stays NB=4: carry savings ~0.3 inst/elem, net +1-2%.

### Change
Replaced 2D carry tensor `h_carry_2d [NUM_N_BLOCKS, NB]` with scratch-buffer carry via `tl.load/tl.store` in the NB-blocked path. Added NB=1 to config list. Wrapper allocates scratch for both small-N and large-N paths.

### Results

| Metric | e042 | e040 (best) |
|--------|------|-------------|
| Geomean vs CUDA | 1.0912x | 1.0990x |
| vs best | 0.9929x | — |
| Worst shape | B1_D1536_L512_N16 0.840x | B1_D1536_L8192_N16 0.869x |
| Shapes above 1.0x | 23/28 | 22/28 |

run_id: 20261205-075240-bench-e042

### Verdict: REJECTED

Geomean 1.0912x vs best 1.0990x (-0.71%, within noise but not an improvement). No acceptance via G3(a) or G3(b) since geomean decreased.

### Lesson
Scratch carry for the small-N NB-blocked path does not improve over 2D row-masked carry on L4. L1 load/store latency offsets FSEL savings from eliminating row-masked gather/scatter. NB=1 configs were not selected by the autotuner. This confirms e020's finding generalizes from sel-matrix to 2D carry: at N=16 (small BLOCK_N), register-based carry mechanisms beat scratch L1 on both A10G and L4, regardless of which register mechanism is used. The 2D carry overhead scales with NUM_N_BLOCKS but remains cheaper than the constant L1 latency cost of scratch.

## e043 — FFMA fusion of delta+dbias+LOG2E

**Target GPU:** NVIDIA L4
**Kernel:** kernels/scan_v039.py
**Parent:** e040 (scan_v036.py)
**Tags:** fusion, precision

### Hypothesis
Fuse `delta + dbias` (FADD) and `delta * LOG2E` (FMUL) into single FFMA: `delta * LOG2E + dbias_log2e` where `dbias_log2e = dbias * LOG2E` is precomputed outside L-loop. Softplus threshold adjusted to log2 domain. Saves 1 instruction per L-element.

### Prediction
Timing: ~3-5% improvement. inst/elem 20.4 to ~19.4 (-1.0). FADD drops ~1/elem, FMUL drops ~1/elem, FFMA rises ~1/elem. Issue-bound: instruction savings = time savings. Geomean: 1.099x to ~1.13-1.15x.

### Implementation
Replaced two-step delta computation (`delta + dbias` then `delta * LOG2E`) with single `delta * LOG2E + dbias_log2e` in all kernel paths. Precomputed `dbias_log2e = dbias * LOG2E` outside L-loop.

### Results

| Gate | Result | Run |
|------|--------|-----|
| G0 | PASS | harness integrity OK |
| G2 | PASS (28 shapes) | 20261205-092716-check-e043 |
| G1 | PASS (env_drift=false) | 20261205-093902-bench-e043 |
| G3 | FAIL | 20261205-093902-bench-e043 |

| Metric | e043 | e040 (best) |
|--------|------|-------------|
| Geomean vs CUDA | 1.1001x | 1.0990x |
| vs best | 1.0026x | — |
| Worst shape | B1_D1536_L8192_N16 0.906x | B1_D1536_L8192_N16 0.869x |
| Shapes above 1.0x | 22/28 | 22/28 |

run_id: 20261205-093902-bench-e043

12 shapes regressed beyond 2% noise band. Worst regressions: B8_D2048_L8192_N16 -11.3%, B8_D5120_L2048_N16 -7.5%, B8_D4096_L8192_N16 -6.2%. Large B8 shapes uniformly slower.

### Verdict: REJECTED

G3(a) FAIL: geomean improvement +0.26% (within 2% noise). G3(b) FAIL: 12 shapes regressed beyond noise band.

### Lesson
FFMA fusion of `delta+dbias` and `delta*LOG2E` does not help. The compiler likely already fuses the original two-instruction sequence, or the changed operand order disrupts autotuning. The precomputed `dbias_log2e` adds register pressure that hurts large shapes. This parallels e025 (explicit tl.fma) and e006/e016 (hand-hoisting): Triton's compiler already handles these algebraic patterns. Don't retry arithmetic restructuring unless it eliminates instructions the compiler provably cannot (like e028's cross-domain cancellation).

## e044 — Expanded autotune configs: larger BLOCK_L with multi-warp

**Target GPU:** NVIDIA L4
**Kernel:** kernels/scan_v040.py
**Parent:** e040 (scan_v036.py)
**Tags:** autotune, num_warps, chunk_L

### Hypothesis
Extend config space with BLOCK_L={1024,2048} paired with num_warps={4,8} for both small-N and large-N kernels. Prior multi-warp experiments (e001/e005/e035 on A10G) kept BLOCK_L constant and just added warps. Larger BLOCK_L reduces chunk count per L (fewer scans, fewer carry updates), and is only reachable with multi-warp execution due to register pressure.

### Prior related
- e001 (num_warps=4 on sequential kernel, A10G): 3.3x slower
- e005 (num_warps={2,4} on v004 same BLOCK_L, A10G): rejected
- e035 (num_warps=2 for NB=BLOCK_N path, A10G): rejected
- e042 (NB=1 + scratch carry, L4): rejected
Diff: all prior multi-warp experiments used same BLOCK_L. This extends BLOCK_L to 1024/2048.

### Predicted effect
Autotuner may select BLOCK_L=1024/2048 on large-L shapes, reducing chunk count and total SHFL. For L=2048: 1 chunk vs 4. Expected 1-3% if selected.

### Results (G3)

| Metric | e040 (best) | e044 |
|--------|-------------|------|
| Geomean vs CUDA | 1.099x | 1.084x |
| Worst shape | B1_D1536_L8192_N16 0.869x | B1_D1536_L8192_N16 0.866x |
| Shapes above 1.0x | 22/28 | 21/28 |

run_id: 20261205-102539-bench-e044

6 shapes regressed beyond 2% noise band. Worst: B8_D2048_L2048_N16 -9.8%, B8_D2048_L512_N16 -9.3%. Expanded config space disrupted autotuning stability without net benefit.

### Verdict: REJECTED

G3(a) FAIL: geomean 1.084x vs best 1.099x (-1.4%). G3(b) FAIL: 6 shapes regress >2%.

### Lesson
Inter-warp synchronization in `tl.associative_scan` offsets SHFL reduction from fewer chunks. Combined with e001/e005/e035/e042: all multi-warp, occupancy, and config-expansion approaches are dead ends.

---

## e045 — Autotuner robustness diagnostic (L4)

**Target GPU:** NVIDIA L4
**Parent:** e040
**Kernel:** scan_v036.py (unchanged)
**run_id:** 20261205-104643-bench-e045

### Hypothesis
L4 autotuner may pick suboptimal configs due to insufficient warmup under thermal throttling (median SM clock 59% of boost, e027). Diagnostic: time all 22 valid small-N configs on 3 shapes after 30s sustained warmup. Report autotuner pick vs true best.

### Prior related
None. First autotuner robustness diagnostic.

### Predicted effect
Diagnostic only. If picks match within 2%: verdict info. If >2% off: proceed to Idea 2b.

### Results

All 3 shapes: autotuner pick = true best (0.0% gap).

| Shape | Autotuner Pick | True Best | Gap |
|-------|---------------|-----------|-----|
| B1_D2048_L512_N16 | BL=256 NB=4 nw=1 | BL=256 NB=4 nw=1 | 0.0% |
| B1_D1536_L8192_N16 | BL=512 NB=4 nw=1 | BL=512 NB=4 nw=1 | 0.0% |
| B8_D2048_L2048_N16 | BL=512 NB=4 nw=1 | BL=512 NB=4 nw=1 | 0.0% |

Additional findings:
- num_warps=2 is 2-3x slower than num_warps=1 on most configs (confirms e035/e044)
- NB=4 dominates over NB=2 and NB=8 on all shapes
- BL=512 wins on large L; BL=256 wins on small L=512

### Verdict: INFO

Autotuner is not a source of performance loss on L4. Triton's default autotuner warmup is sufficient even under thermal throttling. No action needed from Idea 2(b).

### Lesson
L4 autotuner picks are optimal under sustained thermal load. Autotuner robustness is not a performance bottleneck. Remaining gap vs CUDA (3.3 inst/elem) is in Triton's scan lowering, not config selection.

### Lesson
Multi-warp + larger BLOCK_L does not help on L4. The autotuner either does not select the new configs, or when it does, the inter-warp synchronization overhead in `tl.associative_scan` offsets the SHFL reduction from fewer chunks. Combined with e001/e005/e035/e042: all multi-warp, occupancy, and config-expansion approaches are exhausted. The 3.3 inst/elem gap vs CUDA on L4 is in Triton's scan lowering, not in the config space. Future progress requires algorithmic changes to the scan or Triton compiler improvements.

## e046 — D-blocking retry (BLOCK_D=2 for B/C load sharing)

**Target GPU:** NVIDIA L4  
**Parent:** e040 (scan_v036.py)  
**Kernel:** scan_v041.py  
**Tags:** tiling, block_d, autotune

### Evidence
Prior: e002 (A10G pre-v007, autotuner chose BD=1), e011 (A10G v007, carry overhead offset savings, geomean neutral). Neither tested on L4.

### Prediction
If autotuner picks BD=2: 2-5% geomean gain from ~39% B/C traffic reduction. If BD=2 never picked: confirms D-blocking incompatible with register budget.

### Change
Added BLOCK_D=2 configs to small-N kernel NB-blocked path. BD=2 constrained to BL<=128 to stay within 255 reg/thread hardware cap. Each program handles 2 adjacent d-channels sharing B/C loads. Grid size halved for BD=2. BD=1 path byte-identical to v036.

### Results

Geomean vs CUDA: 1.0979x. vs best (1.099x): 0.999x. 22/28 above 1.0x.
run_id: 20261205-111920-bench-e046. env_drift: false.

Autotuner never selected BLOCK_D=2. All shapes used existing BD=1 configs (BL=256 or BL=512). The BL<=128 constraint makes D-blocking uncompetitive: BL=512 amortizes scan overhead better than BD=2 at BL=128 saves B/C loads.

### Verdict: REJECTED

Geomean 1.0979x vs best 1.099x (0.999x, within noise). No Pareto improvement. D-blocking incompatible with register budget on sm_89.

### Lesson
D-blocking (BLOCK_D>1) for B/C sharing is a dead end for this scan kernel on both A10G (e002, e011) and L4 (e046). The 255 reg/thread cap forces BL<=128 when BD=2, but the kernel needs BL>=256 to amortize scan and carry overhead. The B/C memory traffic reduction (~39%) cannot compensate for the lost BL amortization. Add to dead ends.

## e047 — Large-N config re-tune

**Target GPU:** NVIDIA L4
**Parent:** e040 (scan_v036.py)
**Kernel:** scan_v042.py

### Evidence
Ideas queue item #5: expand large-N kernel config space. N>=32 shapes (3/28) already strong on L4 (1.11-1.19x). Prior e014 rejected intermediate NB on A10G, but that was before scratch carry (e029).

### Prediction
N>=32 shapes +2-5% from better configs. Geomean +0.5%.

### Change
Added NB=32 to NB-blocked path in `_configs_large()`. Added BL={256,512} to NB==BLOCK_N fallback path. No kernel logic changes — config space only.

### Results
run_id: 20261205-120448-bench-e047

| Shape | e040 | e047 | Δ |
|-------|------|------|---|
| B8_D2048_L2048_N32 | 1.189 | 1.179 | -0.9% |
| B8_D2048_L2048_N64 | 1.106 | 1.121 | +1.3% |
| B8_D2048_L2048_N128 | 1.121 | 1.122 | +0.1% |
| Geomean (28 shapes) | 1.099 | 1.098 | -0.1% |

Geomean 1.0979x vs best 1.0990x (0.999x). N=16 shapes unchanged (identical kernel path). N>=32 changes all within noise. No Pareto improvement.

### Verdict: REJECTED

### Lesson
Expanding large-N config space (NB=32, larger BL for NB==BLOCK_N) does not help on L4. Autotuner already selects near-optimal configs from existing set. Matches e014 finding on A10G. Config space is not the bottleneck for N>=32 performance.

## e048 — Last-column extraction via tl.trans

**Target GPU:** NVIDIA L4
**Parent:** e040 (scan_v036.py)
**Kernel:** scan_v043.py
**Idea #6** from Ideas queue.

### Hypothesis
Replace carry extraction `tl.sum(tl.where(is_last[None, :], h_all, 0.0), axis=1)` with transposed layout: `tl.trans(h_all)` then `tl.sum(tl.where(is_last[:, None], h_all_t, 0.0), axis=0)`. Transposing changes Triton's register layout, potentially reducing SHFL/FSEL instructions for the reduction across BLOCK_L.

### Prediction
If tl.trans helps: -0.3 to -0.5 inst/elem from carry extraction FSEL/FADD, ~1-2% speedup. More likely: tl.trans adds register reshuffling overhead, net zero or slight regression.

### Results
run_id: 20261205-133123-bench-e048 (node gpu-dy-gpu-cr-173)

Geomean vs CUDA: 1.1164x. Best (e040): 1.099x. Ratio: 1.0172 (+1.72%).

With per-shape L4 noise bands:
- 4 shapes improve beyond band (mostly B1 small-D with wide bands)
- 4 shapes regress beyond band: B1_D5120_L8192 (-2.8% vs 2.2%), B8_D4096_L8192 (-4.3% vs 2%), B8_D5120_L2048 (-4.9% vs 2.5%), B8_D5120_L8192 (-5.3% vs 2%)

G3(a): FAIL — +1.72% within 2% global noise band.
G3(b): FAIL — 4 shapes regress beyond per-shape bands.

### Verdict: REJECTED

### Lesson
tl.trans before carry extraction does not change Triton codegen meaningfully. The transpose likely just reshuffles registers without changing the reduction pattern. Carry extraction via tl.where+tl.sum cannot be optimized at the Triton IR level — confirmed alongside e040 attribution finding that carry extraction (~1.1 inst/elem) requires warp shuffle intrinsics or compiler changes. All Ideas queue items now exhausted on L4.

---

## e049 — Port e040 (broadcast strength reduction + boolean carry) to A10G

**Target GPU:** NVIDIA A10G
**Parent:** e034 (scan_v031.py, A10G best 1.115x)
**Kernel:** scan_v036.py (same as L4 best e040)
**Port from:** e040 (L4 1.099x)

### Hypothesis
scan_v036.py adds boolean carry extraction and broadcast strength reduction on top of v031. On L4 this gave +4.67% over e029. On A10G, e034 (v031) already has broadcast strength reduction but not the boolean carry mask. The boolean tl.where optimization and FMUL reduction should transfer.

### Prediction
+1-3% over e034 on A10G. Boolean carry mask triggers better compiler codegen as seen on L4.

### Results
run_id: 20261206-030255-bench-final-a10g (node gpu-dy-gpu-cr-26)

Geomean vs CUDA (27 unique, in-run): 1.1485x. Best (e034): 1.1019x. Ratio: 1.042 (+4.2%).
Referee: 20261206-030255-bench-referee-final-a10g, geomean 1.1526x (consistent).

25/27 shapes above 1.0x vs CUDA.
Worst: B1_D2048_L512_N16 at 0.963x.
Best: B8_D4096_L512_N16 at 1.333x.

Note: earlier external-baseline computation gave 1.1386x; the in-run speedup (CUDA measured same session) is the official number.

G3 per-shape check vs e034:
- 1 shape regresses beyond band: B8_D2048_L2048_N32 (time_ratio 1.0419, band 2.0%)
- All other shapes within or improved beyond band.

| Gate | Result | Run |
|------|--------|-----|
| G0 | PASS | harness integrity OK |
| G2 | PASS (28 shapes, 4 seeds) | 20261206-030255-check-final-a10g |
| G1 | PASS (env_drift=false) | 20261206-030255-bench-final-a10g |
| G3(a) | PASS — +4.2% exceeds 2% global noise band | 20261206-030255-bench-final-a10g |
| G6 | PASS — referee 1.1395x consistent | 20261206-030255-bench-referee-final-a10g |

### Verdict: ACCEPTED via G3(a)
New A10G best. Geomean 1.1485x (+4.2% over e034, 27-unique in-run).

### Lesson
Boolean carry extraction transfers from L4 to A10G. The compiler codegen improvement from tl.where with boolean mask is architecture-independent.
