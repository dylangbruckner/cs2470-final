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
Zero spills at 255 regs in all profiled configs. N=128 gap is instruction count (v012 27.0 vs cuda 16.1 inst/elem; bench 12894 vs 9023 us), not spills or DRAM. v012 ALU pipe (int/compare/select) 44% vs cuda ~21–27%
- Autotune stability is settled (e013, run twice from a cold cache: configs and per-shape speedups agree within ~1.3%). Do not spend iterations on stability or measurement-only experiments. If one is ever needed, its verdict is "info" and it never touches the leaderboard or triggers the referee.
0a. ~~Autotune stability check~~ — done by human: v007 and v012 each reproduce within ~1% across two runs (compare_runs: e007 vs 124356-referee, e012 vs 173800-referee). The e012 profile mismatch was a profiler bug (captured an autotune trial launch); fixed via scripts/profile_driver.py + NVTX. Trust profiles only from after that fix.
- profile.sh pins the config chosen without ncu (ncu can flip autotuning on small shapes). Always state profiled config vs bench config.
- v012 on B8 N=16 runs out of issue slots: 255 regs, 16% occupancy, top stall = selected. Instructions removed = time saved. CUDA 19 inst/elem, v012 29.4.
- At N=128 v012 picks the v007 fallback (NB=128, BLOCK_L=16, 255 regs), not the NB-blocked path.
- num_warps=1 occupancy: 255 regs -> 8 blocks/SM -> 640 resident programs; 128 regs -> 1280. B1_D2048 = 2048 programs = 3.2 waves at 255 regs.
0. **(Next) Retry NB-blocking, built so it cannot regress below v007.** e009 tested only NB ∈ {1,2,4} (no NB = BLOCK_N fallback), used runtime one-hot gather/scatter for carries (sel matrices + several tl.sum per N-block per chunk), and only num_warps=1. Rules for this retry:
   - Start from a copy of scan_v007.py. Add NB as a constexpr; when NB == BLOCK_N, use a constexpr branch whose code is v007's exactly (same carry handling, no folding).
   - For NB < BLOCK_N: loop over N-blocks with `tl.static_range(0, BLOCK_N, NB)` so the block offset is a compile-time constant and the carry gather/update masks fold to constants. Only allow configs where BLOCK_N / NB ≤ 16 (limits unrolling/compile time).
   - Autotune set: every v007 config with NB = BLOCK_N, plus NB ∈ {2, 4, 8} × BLOCK_L ∈ {128, 256, 512} × num_warps ∈ {1, 2}.
   - First verify on 2 shapes that the NB = BLOCK_N path times within noise of v007; then run the full gates.
   - Report the NB/BLOCK_L/num_warps the autotuner picked per shape, plus thread instructions/element for B1_D2048_L512_N16 and B8_D2048_L8192_N16.
   - Success: geomean beyond noise over e007, no shape regressing beyond its band. If it fails, write a full LOG.md entry with the profile and drop the N-inner direction for good.
   Tags: dstate, autotune, registers
1. Targeted config superset (cheap). All v012 configs, plus: for N>=64, NB-blocked NB in {8,16,32} x BLOCK_L in {64,128,256}, and fallback BLOCK_L in {32,64}. For small grids (B*D < ~1280), num_warps in {2,4} variants and lower-register configs. Use prune_configs_by on N and B*D so each shape benches <= ~12 configs. The autotune key must include N, L and B (or B*D). G4: profile N=128 and B1_D2048_L512 with pinned configs and check n_spills.
2. exp2 trim. Precompute A*log2(e) once per program and use tl.exp2(delta*A2) instead of tl.exp(delta*A). Confirm in SASS that one FMUL per element disappears. In the same pass, hoist any other per-element op that is really per-row or per-chunk. Also: a constexpr EVEN flag via @triton.heuristics (L % BLOCK_L == 0 and N % NB == 0) that drops all masks and tl.where boundary handling, with the masked path kept for uneven shapes. Check that ISETP/SEL counts drop in SASS.
4. SKIP — small shapes are blocked pending a human update (likely Python-wrapper overhead, not the kernel). Do not add kernel launches.
5. FMA-friendly scan combine (existing).
6. D-blocking. B and C depend on (b,n,l), not d. If v012 maps one (b,d) row per program, each program reloads 2*N*L*dtype bytes of B/C (N=128, L=2048, fp32: 2.1 MB x 16384 programs = 34 GB of L1 requests). Check the profiles' L1 hit rate, L2->L1 bytes and LSU share first. Then add a constexpr BLOCK_D of rows per program that share each B/C tile load; BLOCK_D=1 must reproduce v012 exactly. Autotune BLOCK_D in {1,2,4}, shrinking NB/BLOCK_L to stay at <=255 regs with zero spills.
## Environment
- torch 2.6.0+cu124, triton 3.2.0, mamba-ssm 2.2.4
- ncu: /usr/local/cuda-13.0/bin/ncu (always full path)
- GPU partition: may get L4 or A10G. Check status.sh for current model.
