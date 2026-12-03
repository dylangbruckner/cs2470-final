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

## Ideas queue
### Suggested newly by Claude chat
0. **(Do next) Fix e002's autotune key:** add `batch` to the `triton.autotune` key (e.g. key=['batch','dim','seqlen','dstate']). e002 regressed 33–54% vs e000 on B8_D4096_L512, B8_D4096_L2048, B8_D5120_L512 and B8_D5120_L8192 because B=1-tuned configs were reused for B=8. Success = no shape slower than e000 beyond its noise band, and geomean ≥ e002. Tags: autotune, launch_config
0. **Choose BLOCK_D per shape so the grid has ≥ 4× the SM count in programs** (A10G: 80 SMs; read SM count from `torch.cuda.get_device_properties`). Small B·D shapes need small BLOCK_D, or the L-split from idea 2. Tags: launch_config, block_d
1a. **Per-timestep vector form (do first):** each program owns h[BLOCK_D, N] in FP32. Loop over l: load u/Δ/z as [BLOCK_D] vectors (strided, but consecutive steps reuse the same cache lines from L1), load B/C[:, l] as [N] (shared by all BLOCK_D channels), update h, store out[BLOCK_D]. Size num_warps so BLOCK_D×N spans the threads (e.g. 32×16 → 4 warps). Autotune BLOCK_D ∈ {16,32,64}, num_warps ∈ {2,4,8}. Tags: tiling, block_d
1b. **Chunked parallel scan (after 1a):** per chunk of BLOCK_L, load coalesced [BLOCK_D, BLOCK_L] tiles and run tl.associative_scan along L with combine (a1,b1),(a2,b2) → (a1·a2, a2·b1 + b2), carrying h between chunks. This is closer to how the CUDA kernel works (block-level scan over L). Watch register pressure: BLOCK_D·N·BLOCK_L values live. Tags: chunk_L, pipelining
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
