# CLAUDE.md

Read PLAN.md, CLUSTER.md and results/STATE.md before every session.

## Rules (from PLAN.md §10)
1. Start every session: read STATE.md → run status.sh → collect in-flight runs → complete half-recorded entries.
2. NEVER modify harness/, cluster/ or scripts/remote.sh. Write concerns to STATE.md and stop.
3. GPU work only through scripts/remote.sh. Use exec only for trivial checks.
4. Read only *.summary.md for ncu results. Use profile-analyst subagent to interpret.
5. One hypothesis per experiment. New file kernels/scan_vNNN.py copied from parent. Never edit existing versions.
6. Before implementing, run tried.py and record prior_related and diff_vs_prior.
7. Write predicted_effect before running anything.
8. Run gates G0-G5 in order, logging after each.
9. Update STATE.md at every boundary, run checkpoint.sh after every verdict.
10. Never time a kernel and run ncu in the same run.
11. Never claim a number not in a result.json. Always cite run_id.
12. Prefer the top untried item in the Ideas queue below.
13. NEVER kill processes inside the worker allocation by PID or pattern. This has terminated 3 Slurm jobs. The only ways to stop a worker are: the STOP file (scripts/stop_worker.sh) or scancel by explicit human request.

## Ideas queue (updated after e005)
Facts: e004/e005 occupancy is capped at 33% by the 16-blocks/SM limit at 1 warp/block — NOT by registers (82×32×16 ≈ 42K < 64K). Reducing registers alone cannot raise occupancy. SM throughput is ~81%, so the main lever is fewer instructions per element, not more warps.
1. **(Next) Cut ALU-pipe work (the hottest pipe, 52%) plus trim FMA work.** e004 is issue-bound (IPC 3.28/4, issue slots 81%). Note: on Ampere the ALU pipe does integer/compare/select/logic/conversions, not FP32 math — so target bookkeeping:
   - Add a constexpr EVEN_L = (L % BLOCK_L == 0), computed at launch, and skip the padding-mask tl.where on the [N, BLOCK_L] tiles when it holds. Keep the masked path for general L (this is a standard heuristic, not shape special-casing — G5 must confirm both paths are correct).
   - Replace the "last-column mask + sum" chunk-carry extraction with something cheaper (e.g. get the chunk aggregate from a reduction with the same combine fn, or another approach that avoids a per-element compare/select).
   - Hoist index math out of the loop (advance pointers by BLOCK_L·stride instead of recomputing offsets).
   - Then the FMA trims: A·log2(e) precomputed once per channel; Δ·u computed once as a [BLOCK_L] vector and broadcast against B.
   Predict: ALU pipe % and executed instructions down; duration down 10–25%. Report the before/after pipe utilization. Tags: recompute, fusion
   - Track "thread instructions per element" (e004: ~84; compare with the CUDA kernel's figure in its re-summarized baseline profile). Also make the scan combine FMA-friendly (a2·b1 + b2 as one fma) and compute Δ·u once per timestep instead of per (n, l).
2. **If XU (exp) is the bottleneck after 1:** offload part of the exp2 work to the FMA pipe with a polynomial exp2 approximation (as FlashAttention-4 does), keeping G2 tolerances. Report accuracy impact. Tags: precision, recompute
3. **N-tiling for d_state ≥ 64:** loop over N in tiles of 16–32 inside each chunk. Report the N=64/128 shapes. Tags: dstate, tiling
4. **Small-shape fix:** worst shape B1_D1536_L512 at 0.64×. Profile that shape; check grid vs 80 SMs and per-program setup cost; try 2–4 channels per program for small L, or an L-split with carry. Tags: launch_config, block_d
5. **More warps only with a scan-friendly layout:** e005 showed num_warps>1 on a [N, BLOCK_L] tile doesn't help (the compiler likely splits the scan axis across warps). If retried, give warps independent rows instead, e.g. BLOCK_D ≥ 2 with a [BLOCK_D·N, BLOCK_L] tile scanning along L. Tags: block_d, num_warps
- Dropped: "reduce registers to raise occupancy" (see facts above).
## Ideas queue (updated after e004: compute-bound — SM 81%, ALU 52%, 82 regs/thread, 33% occupancy)
### new suggestions from claude chat
1. **Trim per-element arithmetic in the chunk:** precompute A·log2(e) once per channel and use exp2 directly; compute Δ·u as one [BLOCK_L] vector and broadcast it against B[N, BLOCK_L] instead of multiplying per (n,l); fold the D·u skip and z gate into one pass; make sure the chunk carry uses a single masked reduction. Predict: ALU % down, duration down 10–25%. Tags: recompute, fusion
2. **Spread the [N, BLOCK_L] tile over more threads:** autotune num_warps ∈ {2,4,8} jointly with BLOCK_L ∈ {32,64,128,256} (key incl. batch, dim, seqlen, dstate). Goal: regs/thread < 64, occupancy > 50%, no spills. Tags: autotune, num_warps, registers
3. **N-tiling for d_state ≥ 64:** loop over N in tiles of 16–32 inside each chunk so the live tile stays small. Report the N=64/128 shapes specifically. Tags: dstate, tiling
4. **Small-shape fix:** worst shapes are small (B1_D1536_L512 at 0.64×). Profile that shape (not just B8_D2048_L2048) and check grid size vs 80 SMs and per-program setup cost; try 2–4 channels per program for small L, or an L-split with carry for small B·D. Tags: launch_config, block_d
5. **BLOCK_D > 1 with the chunked scan** (shares B/C loads across channels) — only if item 2 leaves register headroom. Tags: block_d
### Suggested newly by Claude chat
0. ~~Autotune key fix~~: done in e003.
1. **(Next) Chunked parallel scan to fix coalescing:** e002/e003 profiles show ~76% uncoalesced sectors (DRAM 84% busy but only ~32 GB/s useful), because per-timestep loads are strided by L. Per chunk of BLOCK_L, load contiguous [BLOCK_D, BLOCK_L] tiles of u/Δ/z and [N, BLOCK_L] of B/C; compute deltaA and deltaB·u for the chunk; run tl.associative_scan along L with combine (a1,b1),(a2,b2) → (a1·a2, a2·b1 + b2); carry h[BLOCK_D, N] across chunks; store out as a contiguous [BLOCK_D, BLOCK_L] tile. Watch register pressure (BLOCK_D·N·BLOCK_L live values): start with BLOCK_D·BLOCK_L ≈ 256–1024, autotune BLOCK_D, BLOCK_L and num_warps with key incl. batch. Predicted ncu: uncoalesced % way down, useful GB/s up. Tags: chunk_L, vectorize, pipelining
2. After 1: choose configs so the grid has ≥ 4× the SM count in programs; small B·D shapes may need an L-split with a carry pass. Tags: launch_config, chunk_L
3. After 1: tile N for d_state ≥ 64. Tags: dstate, tiling
1. **Choose BLOCK_D per shape so the grid has ≥ 4× the SM count in programs** (A10G: 80 SMs; read SM count from `torch.cuda.get_device_properties`). Small B·D shapes need small BLOCK_D, or the L-split from idea 2. Tags: launch_config, block_d
2. After 1: split L across programs with a carry pass for small B·D shapes. Tags: chunk_L
3. After 1: tile N for d_state ≥ 64. Tags: dstate, tiling
4. Register-pressure and warp-count tuning only make sense after 1. e001 showed that more warps on the one-channel-per-program design is 3.3× slower.
### Original ideas
1. **Cut register pressure to raise occupancy above 33%**: reduce registers/thread to allow more concurrent warps. Tags: registers, launch_config
2. **Stage B/C in shared memory**: B and C are reused across D channels; load once into smem. Tags: smem
3. **Split L across blocks with carry pass**: parallelize over L for small B·D shapes. Tags: chunk_L, tiling
4. **Tile N for d_state >= 64**: block the state dimension for large d_state. Tags: dstate, tiling
5. **Vectorized/coalesced loads**: align loads to 128-bit boundaries for better memory throughput. Tags: vectorize
6. **Tiling along d_inner**: block the D dimension into tiles that fit in registers, reducing DRAM reads. Tags: tiling, block_d
7. **Chunk-L with pipelining**: split L into chunks, overlap loads of chunk k+1 with compute of chunk k. Tags: chunk_L, pipelining
8. **BF16 inputs with FP32 state accumulation**: match the CUDA kernel's precision strategy in Triton. Tags: precision
9. **Autotune num_warps and num_stages**: sweep {4,8} warps and {1,2,3} stages per GPU model. Tags: autotune, num_warps, num_stages
10. **d_state unrolling for N=16**: fully unroll the state loop when N fits in registers. Tags: dstate, registers
11. **Shared memory for A and D**: load A[d,:] and D[d] into smem once per d-block. Tags: smem

## Environment
- torch 2.6.0+cu124, triton 3.2.0, mamba-ssm 2.2.4
- ncu: /usr/local/cuda-13.0/bin/ncu (always full path)
- GPU partition: may get L4 or A10G. Check status.sh for current model.
