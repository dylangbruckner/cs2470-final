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

## Ideas queue (updated 2026-12-04, after e021)

Facts:
- Current best: e017 (wrapper diet, scan_v016.py), 1.034x.
- Profiles: trust only those from after the profile_driver.py + NVTX fix. profile.sh pins the config chosen without ncu (ncu can flip autotuning on small shapes); always state the profiled config vs the bench config.
- B1_D2048_L512_N16 is a true autotune tie (NB=4/BL=512 vs NB=16/BL=64, both 61.4 us).
- Autotune stability is settled (e013). No stability or measurement-only experiments. If one is ever needed, its verdict is "info" and it never touches the leaderboard.
- Zero spills at 255 regs in every profiled config.
- num_warps=1 occupancy: 255 regs -> 8 blocks/SM -> 640 resident programs; 128 regs -> 1280.
- Instruction gap, thread inst/elem at B8 L2048: v012 27.6 (N16) / 25.0 (N128) vs CUDA 17.1 / 14.3. Excess: FSEL +3.3, FMUL +2.5, FFMA +2.1, SHFL +1.4, SEL +1.1, FADD +1.0. MUFU is equal. SHF ~2.2 is likely the bf16 unpack of B/C (CUDA does the same with PRMT ~2.2): not a target.
- At N=16 the kernel is issue-bound (top stall = selected): instructions removed = time saved.
- bench's event timing includes the Python wrapper. e017 cut the wrapper overhead; measure with scripts/host_overhead.py.
- Honesty rules: the wrapper allocates a fresh output every call and accepts any contiguous input. No CUDA graphs. No caching keyed on data_ptr or tensor identity. The final report shows kernel-only times next to bench times.
- Hand-hoisting arithmetic (e006, e016) never helps; Triton already eliminates the common subexpressions. Don't retry. (tl.fma in the scan combine is still untested.)
- e014: extra NB configs don't help N=128.
- EVEN_N (e015/e018/e019) and the scratch carry (e020/e021) give real N>=32 gains (N=32 ~+10%, N=64 ~+15%, N=128 ~+32%). Any new constexpr, argument or allocation on the N=16 path shifts autotuning or launch overhead on the B1 shapes. Keep the N=16 kernel untouched; N>=32 work goes in a separate kernel.
- e020: at N=16 the sel-matrix is not the costly part. Scratch made N=16 slower.
- L4 (from e022): v016 seeds the L4 lineage at 0.8915x. L4 noise bands are single-node only. Small shapes have very wide bands, so on L4, G3(b) acceptance must come from shapes with tight bands (B8, large L).

Done: 0a (stability, human), 0 (NB-blocking retry = e012).

Ideas, in order:
1. Split the kernel by dstate (combines e019 + e021). Parent: e017 (v016).
   - v016's kernel stays byte-identical and handles dstate < 32. No new args and no scratch allocation on that path.
   - A second @triton.jit kernel handles dstate >= 32 when dstate is a power of 2 (the wrapper asserts this; anything else goes to v016). It uses the scratch-buffer carry from v019 for NB < BLOCK_N and no N masks anywhere, since dstate == BLOCK_N. It gets its own config list, built from v016's configs valid for that N.
   - The wrapper dispatches on dstate only, never on other shape values.
   - Expected: N=16 unchanged; N=32 ~+10%, N=64 ~+15%, N=128 ~+32%; geomean ~+1.8%. So it should pass via G3(b).
1b. L4 diagnosis (verdict "info"; allowed despite the no-measurement rule; one experiment, L4 only).
   - ncu-profile v016 and cuda on L4 at B8_D2048_L2048_N16 and B8_D2048_L2048_N128: inst/elem, top stalls, opcode table.
   - During one bench of each impl, sample nvidia-smi every 100 ms (clocks.sm, power.draw, clocks_throttle_reasons.active). Report median SM clock and how often the power cap is active.
   - Hypothesis to test: the L4 (72 W) throttles under sustained load, and the kernel with more instructions per element loses more.
   - Also confirm whether BASELINE.md's within_CV is the CV of the 5 trial medians (the correct definition, ADR-010) or the CV over reps. If it's over reps, recompute the L4 noise bands.
2. Instruction attribution at N=16. On the leaderboard kernel at B8_D2048_L2048_N16, report executed FSEL, SEL, SHFL, FMUL, FFMA and FADD per element for each source line. Then fix the biggest source. One experiment.
3. tl.fma in the combine and the y accumulation.
4. Wrapper launch path, only if host_overhead.py shows the leaderboard kernel's pre-launch overhead

If pre-launch is still above CUDA's ~55 us after the basics, skip Triton's per-call argument processing: cache the CompiledKernel per shape after the first call and launch it directly (compiled[grid](*runtime_args)), with the original kernel.fn path kept as a fallback. Re-run check.py on every shape after this change.
## Environment
- torch 2.6.0+cu124, triton 3.2.0, mamba-ssm 2.2.4
- ncu: /usr/local/cuda-13.0/bin/ncu (always full path)
- GPU partition: may get L4 or A10G. Check status.sh for current model.
