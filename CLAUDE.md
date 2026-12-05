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
14. Port-first rule: at session start, if results/PORT_QUEUE.md has a pending port for this GPU, do that port before anything from the Ideas queue. After any accepted experiment, add a pending port for the other GPU.
15. Exhaustion rule: if Ideas queue has no untried items AND last 5 experiments on this GPU were all rejected, write "NEEDS HUMAN: Ideas queue exhausted on <GPU>" at top of STATE.md, touch results/PAUSE, and end session.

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
- e025: explicit tl.math.fma changes nothing (Triton already emits FFMA). Don't retry.
- L4 per-shape run-to-run spread reaches ±3-4% on some N=16 shapes (e024 vs e025). G3(b) must use the per-shape bands in results/baselines/NVIDIA_L4/, not a flat 2% (ADR-017).
- e028 profile (L4, B8_D2048_L2048_N16): 23.0 inst/elem (was 23.8), 78 compiled regs, 16.5% occupancy, top stall = selected. FMUL 5.29/elem (was 6.19, -0.90). FFMA/SHFL/FSEL unchanged. Remaining excess vs CUDA: FMUL +1.59, FFMA +2.05, SHFL +1.37, FSEL +1.38, FADD +1.0.
- Log2-domain softplus fusion (e028) is the first successful arithmetic restructuring. Key: not CSE but cross-domain constant cancellation (LN2*LOG2E=1) the compiler cannot see. e006/e016/e025 tried CSE-style changes — don't retry those.
- L4 runs power-capped under sustained load (e027): median SM clock 1200 MHz (59% of boost), power ~71 W of 72. Issue-bound kernels lose more at low clock. Fewer instructions help twice on L4: less work and less power.
- ncu profiles run at the locked base clock: compare ncu ratios and counts, never ncu durations vs bench.
- The same kernel picks different configs per GPU: A10G -> NB=16/BL=64 (127 regs, 32% occupancy, more inst/elem); L4 -> NB=4/BL=512 (255 regs, 16.5%, fewer inst/elem). Profile on the GPU you're targeting; a mechanism found on one GPU may not be the one that matters on the other.
- Dead ends, don't retry: maxnreg caps (e026 L4, e030 A10G); branchless softplus (e031: tl.where on the [BLOCK_L] vector is already cheap).
- Dead ends, don't retry: num_stages>1 (e010, e033: autotuner never picks it); register carry in the large-N kernel (e032: its scratch carry is L1-resident and already cheap); maxnreg caps (e026, e030); branchless softplus (e031); hand-hoisting arithmetic (e006, e016); explicit tl.fma (e025); tl.reduce with tuple combine (e041: silently wrong in Triton 3.2); scratch carry for small-N NB-blocked path (e042: L1 latency offsets FSEL savings at N=16, confirmed on both A10G e020 and L4 e042).
- e040 L4 attribution (B8_D2048_L2048_N16, e040 profile vs CUDA L4 profile): excess per-elem: SHF +2.15 (bf16 unpack), FSEL +1.38, SHFL +1.22, FFMA +1.17, FADD +0.78, FMUL +0.49. Total 20.4 vs 17.1. Main sources: associative_scan (SHFL, FSEL from lane masking, FFMA from combine+propagation) and carry extraction tl.where+tl.sum (FSEL + FADD). Carry extraction accounts for ~1.1 inst/elem. Cannot be optimized without warp shuffle intrinsics or Triton compiler changes.
- Dead ends, don't retry: num_warps=2 for the NB==BLOCK_N path (e035); N separate 1D scans instead of one 2D scan (e036); wrapper-code trimming (e037: remaining pre-launch gap is inside Triton's dispatch); scratch carry in the small-N kernel (e042); fusing delta+dbias with LOG2E (e043).
- tl.reduce needs a commutative combine; the scan combine is not. Never use tl.reduce with it (e041).
Done: 0a (stability, human), 0 (NB-blocking retry = e012).

Ideas, in order:
1. A10G only, check first (unchanged): compare the current A10G best vs e017 per shape; skip if no B1 shape is >3% below e017.
2. Autotuner robustness.
   (a) Diagnostic, in the same experiment: on B1_D2048_L512_N16, B1_D1536_L8192_N16 and B8_D2048_L2048_N16, time every valid small-N config with bench-style timing after a 30 s warmup load (so the L4 is at its throttled steady state). Report the autotuner's pick vs the true best per shape.
   (b) If any pick is >2% off: raise the autotuner's timing (warmup/rep in triton.autotune, or a do_bench with more reps) and accept per G3. Keep total autotune time per shape under ~20 s.
   Same configs, same kernel; only the selection changes. Never hard-code per-shape configs.
3. D-blocking retry (unchanged from the last restock).
4. Direct CompiledKernel launch for small shapes. After the first autotuned call per shape, cache the CompiledKernel and launch it directly (compiled[grid](*runtime_args)), keeping kernel.fn as the fallback if anything fails. Measure pre-launch with scripts/host_overhead.py before/after on all B1 shapes. Target: close the ~9 us gap to CUDA. check.py on every shape; the wrapper still allocates a fresh output per call.
5. Large-N config re-tune: for the large-N kernel only, NB in {4,8,16,32} x BLOCK_L in {64,128,256,512}, strict superset of the current list, pruned to <=16 configs per shape.
6. Last-column extraction via tl.reshape + tl.split (unchanged from the last restock).

If pre-launch is still above CUDA's ~55 us after the basics, skip Triton's per-call argument processing: cache the CompiledKernel per shape after the first call and launch it directly (compiled[grid](*runtime_args)), with the original kernel.fn path kept as a fallback. Re-run check.py on every shape after this change.
## Environment
- torch 2.6.0+cu124, triton 3.2.0, mamba-ssm 2.2.4
- ncu: /usr/local/cuda-13.0/bin/ncu (always full path)
- GPU partition: may get L4 or A10G. Check status.sh for current model.
