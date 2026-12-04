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
0. **(Next) Retry NB-blocking, built so it cannot regress below v007.** e009 tested only NB ∈ {1,2,4} (no NB = BLOCK_N fallback), used runtime one-hot gather/scatter for carries (sel matrices + several tl.sum per N-block per chunk), and only num_warps=1. Rules for this retry:
   - Start from a copy of scan_v007.py. Add NB as a constexpr; when NB == BLOCK_N, use a constexpr branch whose code is v007's exactly (same carry handling, no folding).
   - For NB < BLOCK_N: loop over N-blocks with `tl.static_range(0, BLOCK_N, NB)` so the block offset is a compile-time constant and the carry gather/update masks fold to constants. Only allow configs where BLOCK_N / NB ≤ 16 (limits unrolling/compile time).
   - Autotune set: every v007 config with NB = BLOCK_N, plus NB ∈ {2, 4, 8} × BLOCK_L ∈ {128, 256, 512} × num_warps ∈ {1, 2}.
   - First verify on 2 shapes that the NB = BLOCK_N path times within noise of v007; then run the full gates.
   - Report the NB/BLOCK_L/num_warps the autotuner picked per shape, plus thread instructions/element for B1_D2048_L512_N16 and B8_D2048_L8192_N16.
   - Success: geomean beyond noise over e007, no shape regressing beyond its band. If it fails, write a full LOG.md entry with the profile and drop the N-inner direction for good.
   Tags: dstate, autotune, registers
1. Wrapper diet. Measure cpu_us and bench_us on all B1 shapes with scripts/host_overhead.py, before and after. Then:
   - cache the selected config per (B,D,L,N,dtype) and call kernel.fn[grid](...) directly after the first autotuned call
   - skip no-op .contiguous() calls
   - assert contiguity and pass dims instead of 14 strides (compute strides in-kernel)
   - keep per-shape grid and constants in a dict
   Kernel math must not change. G2/G3 as usual; G4 = the host-overhead table. Target: v012 cpu_us <= CUDA's ~73 us.
2. EVEN masks + exp2 trim.
   - A constexpr EVEN flag via @triton.heuristics (L % BLOCK_L == 0 and N % NB == 0) drops all masks and tl.where boundary code; keep the masked path for uneven shapes.
   - Precompute A*log2(e) and use tl.exp2.
   Check that FSEL/SEL/ISETP and FMUL drop in the opcode table.
3. Targeted config superset (cheap).
   - All v012 configs, plus for N>=64: NB-blocked NB in {8,16,32} x BLOCK_L in {64,128,256}, and fallback BLOCK_L in {32,64}.
   - prune_configs_by on N and B*D so each shape benches <= ~12 configs.
4. Scan rewrite to cut SHFL (2.12/elem) and FSEL (3.52/elem).
   - Hypothesis: each thread holds only a few contiguous L elements of the scan operand, so tl.associative_scan's cross-lane steps (shuffle + select + combine) repeat every few elements.
   - First dump the TTGIR (compiled.asm['ttgir']) and log the scan operand's sizePerThread/threadsPerWarp.
   - Then put a long contiguous L run in each thread, e.g. reshape the chunk to [NB, lanes, K], scan in-thread along K, scan the per-lane aggregates, and apply the prefix with one FFMA. Or move lanes onto non-scan dims.
   - Success = SHFL+FSEL down >= 3/elem with no time regression. Keep the constexpr fallback to v012.
5. FMA cleanup: write the combine as tl.fma(a2, b1, b2) and accumulate y with tl.fma. Check that FADD and FMUL drop.
6. D-blocking (low priority). Each extra row skips its own B/C loads and bf16 unpack (~1-1.5 inst/elem at BLOCK_D=2) but costs registers.

If pre-launch is still above CUDA's ~55 us after the basics, skip Triton's per-call argument processing: cache the CompiledKernel per shape after the first call and launch it directly (compiled[grid](*runtime_args)), with the original kernel.fn path kept as a fallback. Re-run check.py on every shape after this change.
## Environment
- torch 2.6.0+cu124, triton 3.2.0, mamba-ssm 2.2.4
- ncu: /usr/local/cuda-13.0/bin/ncu (always full path)
- GPU partition: may get L4 or A10G. Check status.sh for current model.
