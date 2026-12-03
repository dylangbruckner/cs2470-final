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
Facts: N-inner restructuring was tried twice (e008 NB=1, e009 NB∈{1,2,4}), but neither included the NB = BLOCK_N fallback to v007 or compile-time (static_range) carry handling — item 0 is the one sanctioned retry, with those fixes. After item 0, don't try N-inner again.
Autotune rule: a new kernel's config set must be a superset of its parent's configs (add, never drop), so the autotuner can always fall back to the parent's behavior on every shape. num_stages > 1 doesn't help this kernel (e010).
0a. **(Do next) Autotune stability check — measurement, no new kernel.** Run bench on kernels/scan_v007.py and kernels/scan_v012.py, twice each, in separate fresh jobs, and record the autotuner's chosen config per shape in each run (print `best_config` after the first call). Red flag motivating this: on B8_D2048_L2048_N16, e012's profile shows the v007 fallback config (identical duration/instructions), yet e012's bench reports +10.1% over v007 on that shape.
   - Report per shape: speedup vs in-run CUDA for each of the 4 runs, the chosen configs, and whether the config differed between runs.
   - If per-shape results or configs vary beyond the noise bands: create v013 = v012 with stable tuning (higher autotune warmup/rep, or a pinned per-shape config table chosen from the runs) and re-measure v007 vs v013 twice. Leaderboard keeps the honest number.
   - Record the conclusion in DECISIONS.md either way. Tags: autotune
0. **(Next) Retry NB-blocking, built so it cannot regress below v007.** e009 tested only NB ∈ {1,2,4} (no NB = BLOCK_N fallback), used runtime one-hot gather/scatter for carries (sel matrices + several tl.sum per N-block per chunk), and only num_warps=1. Rules for this retry:
   - Start from a copy of scan_v007.py. Add NB as a constexpr; when NB == BLOCK_N, use a constexpr branch whose code is v007's exactly (same carry handling, no folding).
   - For NB < BLOCK_N: loop over N-blocks with `tl.static_range(0, BLOCK_N, NB)` so the block offset is a compile-time constant and the carry gather/update masks fold to constants. Only allow configs where BLOCK_N / NB ≤ 16 (limits unrolling/compile time).
   - Autotune set: every v007 config with NB = BLOCK_N, plus NB ∈ {2, 4, 8} × BLOCK_L ∈ {128, 256, 512} × num_warps ∈ {1, 2}.
   - First verify on 2 shapes that the NB = BLOCK_N path times within noise of v007; then run the full gates.
   - Report the NB/BLOCK_L/num_warps the autotuner picked per shape, plus thread instructions/element for B1_D2048_L512_N16 and B8_D2048_L8192_N16.
   - Success: geomean beyond noise over e007, no shape regressing beyond its band. If it fails, write a full LOG.md entry with the profile and drop the N-inner direction for good.
   Tags: dstate, autotune, registers
1. **Small-shape fix (worst shapes ~0.66×, all small B·D/L):** profile B1_D1536_L512_N16 on v007; check grid vs 80 SMs and per-program setup. Try an L-split across programs with a carry-fixup pass, or 2–4 channels per program, only for small B·D (choose via a launch-time heuristic, applicable to any shape — G5 checks). Tags: launch_config, chunk_L
2. **N=128 regression (e007 lost 9% there):** for d_state ≥ 64, use a smaller BLOCK_L / different num_warps configs in the autotune set, or N-tiling with the 2D scan kept per tile. Success: N=64/128 shapes ≥ e004 levels, others unchanged. Tags: dstate, autotune
3. **FMA-friendly scan combine:** make a2·b1 + b2 compile to one fma (ncu: non-fused FP32 32% vs CUDA 23%, est. ~13%). Small, low-risk change on v007. Tags: recompute
4. **Config sweep on v007:** widen the autotune set (BLOCK_L ∈ {32,64,128,256}, num_warps ∈ {1,2}, num_stages ∈ {1,2,3}) and accept only if geomean improves beyond noise. Tags: autotune, num_stages
## Environment
- torch 2.6.0+cu124, triton 3.2.0, mamba-ssm 2.2.4
- ncu: /usr/local/cuda-13.0/bin/ncu (always full path)
- GPU partition: may get L4 or A10G. Check status.sh for current model.
