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
- profile.sh pins the config chosen without ncu. B1_D2048_L512_N16 is a true tie (NB=4/BL=512 vs NB=16/BL=64, both 61.4 us).
- Autotune stability is settled (e013). No stability or measurement-only experiments; if one is ever needed, its verdict is "info" and it never touches the leaderboard.
- Zero spills at 255 regs in every profiled config.
- Instruction gap, thread inst/elem at B8 L2048: v012 27.6 (N16) / 25.0 (N128) vs CUDA 17.1 / 14.3. Excess: FSEL +3.3, FMUL +2.5, FFMA +2.1, SHFL +1.4, SEL +1.1, FADD +1.0. MUFU is equal. SHF ~2.2 is likely the bf16 unpack of B/C (CUDA does the same with PRMT ~2.2): not a target.
- Small shapes are host-bound. bench's event timing includes the Python wrapper. v012 wrapper ~103 us CPU/call vs CUDA ~73. The kernel-only gap at B1_L512 is ~13%.
- Honesty rules: the wrapper allocates a fresh output every call and accepts any contiguous input. No CUDA graphs. No caching keyed on data_ptr or tensor identity. The final report shows kernel-only times next to bench times.
0a. ~~Autotune stability check~~ — done by human: v007 and v012 each reproduce within ~1% across two runs (compare_runs: e007 vs 124356-referee, e012 vs 173800-referee). The e012 profile mismatch was a profiler bug (captured an autotune trial launch); fixed via scripts/profile_driver.py + NVTX. Trust profiles only from after that fix.
- profile.sh pins the config chosen without ncu (ncu can flip autotuning on small shapes). Always state profiled config vs bench config.
- v012 on B8 N=16 runs out of issue slots: 255 regs, 16% occupancy, top stall = selected. Instructions removed = time saved. CUDA 19 inst/elem, v012 29.4.
- At N=128 v012 picks the v007 fallback (NB=128, BLOCK_L=16, 255 regs), not the NB-blocked path.
- num_warps=1 occupancy: 255 regs -> 8 blocks/SM -> 640 resident programs; 128 regs -> 1280. B1_D2048 = 2048 programs = 3.2 waves at 255 regs.
- e015: EVEN_N/EVEN_L constexpr flags: N=128 +37%, N=64 +14%, N=32 +8%, B8_D4096/D5120_L512_N16 +14-15%, but B1_*_L8192_N16 -7 to -10%. Net geomean flat.
- e014: extra NB configs don't help N=128. The NB-blocked path's sel-matrix carry gather/scatter costs more as BLOCK_N/NB grows.
- Hand-hoisting arithmetic (e006, e016) never helps; Triton already eliminates the common subexpressions. Don't retry. (tl.fma in the scan combine is still untested.)
0. **(Next) Retry NB-blocking, built so it cannot regress below v007.** e009 tested only NB ∈ {1,2,4} (no NB = BLOCK_N fallback), used runtime one-hot gather/scatter for carries (sel matrices + several tl.sum per N-block per chunk), and only num_warps=1. Rules for this retry:
   - Start from a copy of scan_v007.py. Add NB as a constexpr; when NB == BLOCK_N, use a constexpr branch whose code is v007's exactly (same carry handling, no folding).
   - For NB < BLOCK_N: loop over N-blocks with `tl.static_range(0, BLOCK_N, NB)` so the block offset is a compile-time constant and the carry gather/update masks fold to constants. Only allow configs where BLOCK_N / NB ≤ 16 (limits unrolling/compile time).
   - Autotune set: every v007 config with NB = BLOCK_N, plus NB ∈ {2, 4, 8} × BLOCK_L ∈ {128, 256, 512} × num_warps ∈ {1, 2}.
   - First verify on 2 shapes that the NB = BLOCK_N path times within noise of v007; then run the full gates.
   - Report the NB/BLOCK_L/num_warps the autotuner picked per shape, plus thread instructions/element for B1_D2048_L512_N16 and B8_D2048_L8192_N16.
   - Success: geomean beyond noise over e007, no shape regressing beyond its band. If it fails, write a full LOG.md entry with the profile and drop the N-inner direction for good.
   Tags: dstate, autotune, registers
1. Salvage e015: make EVEN tunable, not a heuristic.
   - Start from v012, not v014. Put EVEN in Config kwargs as a constexpr.
   - Every v012 config stays as EVEN=False, which must compile to exactly v012. Add EVEN=True variants, pruned to shapes where they are valid (L % BLOCK_L == 0, N % NB == 0 / dstate == BLOCK_N).
   - Keep only e015's mask removal. Drop the A_LOG2E change and the A-via-sel change.
   - If autotuning gets slow, add EVEN=True only for the configs v012 actually selects plus their neighbors.
   - Before submitting, compute from the existing runs 20261203-171902-bench-e012 and 20261203-192125-bench-e015 the geomean you'd get by taking the faster of the two on each shape. That's the ceiling; put it in the prediction.
2. Wrapper diet (unchanged, including the CompiledKernel fallback line).
3. Attribute the excess instructions to source lines, then fix the biggest source. One experiment.
   - Use the ncu source page (Triton emits line info) on the leaderboard kernel at B8_D2048_L2048_N16 and N128.
   - Per Python line, report executed FSEL, SEL, SHFL, FMUL, FFMA and FADD per element. Put the table in the LOG entry.
   - Suspects: sel-matrix carry gather/scatter and A slicing (e014), tl.associative_scan's cross-lane steps, the y reduction over N.
   - If sel-matrix is the top source: keep the per-N-block carry (and A) in a small per-program scratch buffer (global, L1-resident, N floats). Load and store each NB slice by pointer offset, with no one-hot selects.
   - If the scan is the top source: do the layout rewrite (previous item 4).
4. tl.fma in the combine and the y accumulation, only if item 3 shows unfused FMUL+FADD pairs there.
5. D-blocking (low priority).

If pre-launch is still above CUDA's ~55 us after the basics, skip Triton's per-call argument processing: cache the CompiledKernel per shape after the first call and launch it directly (compiled[grid](*runtime_args)), with the original kernel.fn path kept as a fallback. Re-run check.py on every shape after this change.
## Environment
- torch 2.6.0+cu124, triton 3.2.0, mamba-ssm 2.2.4
- ncu: /usr/local/cuda-13.0/bin/ncu (always full path)
- GPU partition: may get L4 or A10G. Check status.sh for current model.
