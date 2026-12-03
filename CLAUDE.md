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
1. **Tiling along d_inner**: block the D dimension into tiles that fit in registers, reducing DRAM reads. Tags: tiling, block_d
2. **Chunk-L with pipelining**: split L into chunks, overlap loads of chunk k+1 with compute of chunk k. Tags: chunk_L, pipelining
3. **BF16 inputs with FP32 state accumulation**: match the CUDA kernel's precision strategy in Triton. Tags: precision
4. **Autotune num_warps and num_stages**: sweep {4,8} warps and {1,2,3} stages per GPU model. Tags: autotune, num_warps, num_stages
5. **Vectorized loads**: use tl.load with BLOCK_SIZE aligned to 128-bit boundaries. Tags: vectorize
6. **d_state unrolling for N=16**: fully unroll the state loop when N fits in registers. Tags: dstate, registers
7. **Fuse softplus + discretization + D skip + z gate**: match the CUDA kernel's fusion scope. Tags: fusion
8. **Shared memory for A and D**: load A[d,:] and D[d] into smem once per d-block. Tags: smem
### Below this are added by my claude chat based on the results so far
9. Reduce register pressure to raise occupancy above 33%.
10. Stage B and C in shared memory, since they're reused across the D channels.
11. Split L across blocks with a carry pass for small B·D shapes.
12. Tile N for d_state=128.

## Environment
- torch 2.6.0+cu124, triton 3.2.0, mamba-ssm 2.2.4
- ncu: /usr/local/cuda-13.0/bin/ncu (always full path)
- GPU partition: may get L4 or A10G. Check status.sh for current model.
