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

## Ideas queue (updated after e006 + CUDA instruction comparison)
Facts: CUDA = 19 thread instructions/element, e004 = 84 (4.4×), same instruction mix → the gap is structural, not individual ops. Triton's compiler already does CSE/constant folding (e006). CUDA keeps the N loop inside each thread, gives each thread several consecutive timesteps (sequential scan in registers, ~1 mul + 1 fma per element), and scans only per-thread aggregates across threads; e004 instead spreads [N, BLOCK_L] across threads so almost every element goes through a 5-level shuffle scan plus cross-thread N-reductions.
G4 rule: judge mechanisms by instruction COUNTS and thread instructions/element (before vs after), not pipe-utilization %, which is a rate and can stay flat when a kernel gets faster. GB/s rising alongside a shorter duration is the speedup itself, not a mechanism.
1. **(Next) CUDA-style mapping: N loop inside, long L chunk across threads.** Chunk-outer loop with a long chunk (BLOCK_L = 256–1024 so each thread owns 8–32 consecutive timesteps). Load Δ, u, z for the chunk once as [BLOCK_L] vectors. Inner loop over N in small blocks NB ∈ {1, 2, 4} (dynamic `range` for large N): load B/C rows [NB, BLOCK_L] contiguously, compute deltaA and deltaBu, run tl.associative_scan along L, accumulate y[BLOCK_L] += Σ C·h. Keep carries as an h_carry[BLOCK_N] vector and update it per n-block with tl.where on the state index (cost O(N) per chunk, negligible). After the N loop: y = (y + D·u)·silu(z), store contiguously. Goal: thread instructions/element far below 84, toward CUDA's 19; regs < 128, no spills. Autotune BLOCK_L, NB and num_warps with key incl. batch/dim/seqlen/dstate. Report instructions/element, pipe utilization and memory throughput vs both e004 and CUDA. Tags: tiling, chunk_L, dstate, registers
2. **FMA-friendly combine:** write the scan combine so a2·b1 + b2 compiles to one fma (Triton has 32% non-fused FP32 vs CUDA's 23%; ncu estimates ~13% from fusing). Small; do after 1 or fold into it. Tags: recompute
3. **Small-shape fix:** worst shape B1_D1536_L512 (0.64×). Profile that shape; check grid vs 80 SMs; try an L-split with carry for small B·D. Tags: launch_config, chunk_L
4. **BLOCK_D > 1** (shares B/C loads across channels) — low priority: it saves memory traffic, and memory isn't the bottleneck until instructions/element drops. Tags: block_d
- Dropped: register-reduction-for-occupancy (e005), hand-trimming arithmetic (e006).

## Environment
- torch 2.6.0+cu124, triton 3.2.0, mamba-ssm 2.2.4
- ncu: /usr/local/cuda-13.0/bin/ncu (always full path)
- GPU partition: may get L4 or A10G. Check status.sh for current model.
