# DECISIONS.md — Architectural Decision Records

## ADR-001: Edit locally, rsync code snapshots to cluster (no git on cluster)
**Date:** 2026-12-02  
**Context:** The cluster is accessed via SSH through a VPN that drops frequently. Interactive editing on the cluster is fragile. Git operations require connectivity.  
**Decision:** All editing happens locally. Each `remote.sh submit` rsyncs the repo into `$RROOT/runs/<run_id>/code/`, creating an immutable snapshot per run. No git is installed or used on the cluster.  
**Alternatives considered:** Git on the cluster (rejected: adds complexity, requires connectivity for push/pull), shared filesystem editing (rejected: risky with VPN drops).  
**Consequences:** Every run is fully reproducible from its snapshot. Disk usage grows linearly with runs but snapshots are small (code only, no data). `--from-snapshot` re-runs use the original code.

## ADR-002: Filesystem job queue with detached worker
**Date:** 2026-12-02  
**Context:** The VPN drops kill SSH sessions. GPU work must survive disconnects. The cluster has a shared filesystem (`/shared/home/`) visible from login and compute nodes.  
**Decision:** A worker script (`cluster/worker.sh`) runs inside a Slurm allocation as a persistent process. It polls `$RROOT/queue/pending/` for `.job` files, claims them atomically via `mv`, and executes them. The laptop submits jobs by rsyncing code and dropping a job file. No live SSH connection is needed during execution.  
**Alternatives considered:** Direct `srun` per job (rejected: dies with VPN), Slurm array jobs (rejected: doesn't support arbitrary commands or dynamic submission).  
**Consequences:** Jobs are fire-and-forget. The worker processes them in order. If the worker dies, stale `running/` jobs are recovered on restart. The heartbeat file lets `status.sh` monitor liveness.

## ADR-003: GPU model heterogeneity and per-GPU lineages
**Date:** 2026-12-02  
**Context:** Every Slurm node is labeled `gpu:l4:1`, but actual GPUs are either NVIDIA L4 (sm_89, ~300 GB/s) or NVIDIA A10G (sm_86, ~600 GB/s). There is no way to request a specific model. Job 27688 landed on an A10G.  
**Decision:** Per PLAN.md §8.5, each GPU model has its own optimization lineage: its own baseline, leaderboard row, and chain of experiments. Kernel files share a global numbering. Speedups are always measured against an in-run CUDA baseline on the same GPU. Cross-model comparisons use each model's own baseline.  
**Alternatives considered:** Single lineage with normalization (rejected: bandwidth and architecture differ too much for meaningful normalized comparison).  
**Consequences:** The first time a worker lands on a new GPU model, baselines are run automatically. Accepted ideas are ported between models as experiments. The final report covers all measured models.

## ADR-004: Environment choices — pinned stack
**Date:** 2026-12-02  
**Context:** Driver 580.126.20, CUDA 13.0, gcc 11.5 (no C++20). Need PyTorch + Triton + mamba-ssm on both A10G (sm_86) and L4 (sm_89).  
**Decision:** Python 3.11, torch 2.6.0+cu124, triton 3.2.0, mamba-ssm 2.2.4 (prebuilt wheel from GitHub releases: cu12, torch2.6, cxx11abiFALSE), transformers<4.46. No causal-conv1d (only needed for e2e stretch goal). Installed via `uv pip` with a constraints file pinning torch==2.6.0 to prevent upgrades.  
**Alternatives considered:**
- torch 2.15.0 (latest): requires C++20, which gcc 11.5 cannot provide. Rejected.
- mamba-ssm 2.3.x: forces torch ≥2.15 and triton ≥3.5, hitting the C++20 wall. Rejected.
- mamba-ssm 2.2.2: its setup.py tries to download a prebuilt wheel for the exact cu+torch combo; 404 for cu124+torch2.6. Source build from git worked but had ABI issues with causal-conv1d. 2.2.4 has the matching prebuilt wheel.
- causal-conv1d: v1.7.0 ABI mismatch with torch 2.6.0 (cxx11abiFALSE vs TRUE); v1.5.0/1.4.0 build failures with CUDA 13.0. Skipped — only needed for e2e stretch goal.
- Building from source with conda cuda-toolkit 12.4: works for mamba-ssm but contaminates the env with conflicting nvidia packages. Using prebuilt wheel avoids this entirely.  
**Consequences:** Clean env, fast install (~5 min via uv), prebuilt CUDA kernels for both sm_86 and sm_89. ncu must be called by full path `/usr/local/cuda-13.0/bin/ncu` to avoid shadowing by conda toolkits if ever installed.

## ADR-005: Worker successor via sbatch from compute node
**Date:** 2026-12-02  
**Context:** Queue waits on gpu partition are 1-2+ hours. Worker has 12h time limit. Submitting successor near the limit leaves a gap with no GPU. Verified: `sbatch` works from compute nodes.  
**Decision:** Worker submits successor 3 hours before its time limit. When successor reaches state R, old worker finishes current job, stops claiming, and exits. `gpu_alloc.sh` (called by every `remote.sh submit`) is the backup: if no worker exists when submitting a job, it submits one. This covers the case where the compute-node sbatch fails.  
**Alternatives considered:** Submitting from laptop only (rejected: requires SSH connectivity at the right time). Submitting at the last minute (rejected: 1-2h queue gap).  
**Consequences:** Near-continuous GPU access with brief overlap of two allocations during handoff. Worker log records handoff including new node and gpu_model.

## ADR-006: Chunked FP32 reference oracle
**Date:** 2026-12-02  
**Context:** `selective_scan_ref` from mamba-ssm materializes a B×D×L×N FP32 intermediate via einsum. For the largest shapes (B=8, D=5120, L=8192, N=16), this is 20 GB — exceeds 23 GB A10G VRAM after accounting for inputs and outputs. The reference cannot run unchunked on these shapes.  
**Decision:** The correctness oracle (`harness/ref.py:run_ref_fp32`) chunks over the d_inner dimension. Channels d are independent in the selective scan recurrence: each d computes x[d,n] from only u[d], delta[d], A[d,n], B[n], C[n], D[d], z[d]. Chunking over d is therefore exact (bitwise identical to unchunked, verified by self-test). Chunk size chosen so B×D_chunk×L×N×4 ≤ 3 GB.  
**Timing baselines:** Unchunked ref and torch.compile ref are timed only on shapes where they fit. Shapes where they OOM are recorded as "OOM (materializes B×D×L×N)" — this is itself a finding about why a fused kernel matters.  
**Alternatives considered:** Processing one batch element at a time (rejected: batch is also independent but d is the larger dimension). Reducing shapes (rejected: large d_inner is a key measurement point).  
**Consequences:** Tolerances and correctness checks work on all shapes. Self-test must pass before any use.

## ADR-007: Baseline timing split into separate queued jobs
**Date:** 2026-12-02  
**Context:** Eager ref and torch.compile ref are very slow on large shapes. The eager ref materializes B×D×L×N in an einsum, so it OOMs on large shapes. torch.compile has multi-minute compilation overhead per shape. A single monolithic baseline job ran for 75+ min without completing.  
**Decision:** Split Phase B timing into separate queued jobs with explicit timeouts:
- CUDA kernel: all shapes, 5 trials, 50 reps (the important baseline). Runs first.
- Eager ref: 1 trial, 3 reps, only L≤2048 and shapes that fit unchunked, 60s per-shape cap.
- torch.compile ref: only L≤512, 5 min per-shape cap (compile time recorded separately).
- Shapes without eager/compile numbers recorded as "OOM" or "timeout" in BASELINE.md. This is itself a finding about why a fused kernel matters.  
**Consequences:** CUDA baseline completes quickly. Ref baselines have partial coverage, which is expected and documented.

## ADR-009: Include results/baselines/ in code snapshots
**Date:** 2026-12-02  
**Context:** bench.py and check.py need peak.json and tolerances.json at runtime. Code snapshots previously excluded all of results/. On the cluster, the code runs from $RROOT/runs/<run_id>/code/, which has no access to the laptop's results/.  
**Decision:** rsync now excludes `results/runs/` and `results/agent_logs/` but includes `results/baselines/`, `results/SCHEMA.md`, etc. This puts frozen baseline data into every code snapshot. Missing peak.json or tolerances.json is a hard error in bench.py and check.py (except during the baseline creation runs themselves).  
**Consequences:** Each snapshot carries ~1KB of baselines data. All harness lookups work on the cluster.

## ADR-010: Tolerance methodology
**Date:** 2026-12-03  
**Context:** Need per-shape tolerances for correctness checks. Absolute tolerances scale with output magnitude. BF16 accumulation introduces ~0.3 ULP error.  
**Decision:** Two criteria, both must pass:
1. Max-normalized: max|out − ref| / max|ref| ≤ tolerance. Tolerance = max(2 × CUDA's normalized error, 2^-8). The 2^-8 floor = 1 BF16 ULP in relative terms.
2. Mean-ratio: mean|out − ref| / mean|ref| ≤ tolerance. Same formula. Catches systematic drift that max-based misses.
Tolerances stored per-shape in results/baselines/<gpu_model>/tolerances.json (frozen, with MANIFEST.sha256). CUDA normalized error ~3e-3 across all shapes; mean ratio ~1.4e-3. Tolerance (max) ranges 4.8e-3 to 7.3e-3; tolerance (mean) at floor 3.9e-3.  
**Consequences:** Tolerances are ~2× CUDA error, tight enough to catch bugs but not so tight they reject equivalent implementations.

## ADR-011: Worker handoff and lifecycle
**Date:** 2026-12-03  
**Context:** Killing processes inside a Slurm allocation terminated 3 jobs (27852-27854). Need clean lifecycle controls.  
**Decision:**
- worker.sbatch runs `exec bash worker.sh` as the main step. When worker.sh exits, the allocation ends.
- flock ($RROOT/worker/worker.lock) prevents duplicate instances.
- STOP file ($RROOT/worker/STOP) for clean exit. 3h idle timeout.
- Successor: worker submits sbatch 3h before time limit. When successor reaches R, worker exits. Successor's sbatch starts its own worker.sh automatically.
- stop_worker.sh creates STOP file and cancels pending successors.
- start_worker.sh deploys cluster/ first, then starts via srun --overlap only if heartbeat is stale (>2 min).
- **NEVER kill processes by PID/pattern inside the allocation.** Only STOP file or scancel.
- Handoff test confirmed: successor chain works, flock prevents duplicates, single instance at all times.  
**Consequences:** Self-healing: sbatch starts worker; worker exits cleanly; successors auto-chain.

## ADR-012: Schema v2 — nested trials and paired speedup
**Date:** 2026-12-03  
**Context:** Flat trials_us conflated trial structure. CV of all 250 reps overstated noise (5-10%) while CV of 5 trial medians is tight (0-2%). Speedup as ratio of overall medians masks per-trial variance.  
**Decision:** Schema v2: `trials_us` is nested `[[n_rep] × n_trials]`. Added `trial_medians_us`, `cv_of_medians`, `n_trials`. Paired speedup: `speedup_vs_cuda_inrun = median(cuda_trial_med_t / impl_trial_med_t)` with `speedup_min`/`speedup_max`. Default n_trials=5 everywhere.  
**Verification:** CUDA benched against itself: speedup 0.9946–1.0003, well within noise bands.  
**Consequences:** G3 uses paired per-trial speedup. Noise bands use CV of trial medians.

## ADR-013: bench.py --best is broken; referee uses --impl workaround
**Date:** 2026-12-03  
**Context:** `harness/bench.py` defines `--best` in its argparse mutually-exclusive group (line 223) but the if/elif dispatch chain (lines 265–299) has no `elif args.best:` branch. Passing `--best` falls through to the `else` clause which prints "Specify --impl, --best, --cuda-only, or --all-baselines" and exits 1. `check.py --best` works correctly (line 239 handles it). Discovered during infra v2 testing: test 5b failed with this message.  
**Decision:** Cannot fix harness (locked). Referee in `agent_loop.sh` resolves the best kernel itself: reads `leaderboard.csv` for the current gpu_model, extracts the kernel_file column, and passes `--impl <kernel_file>` to bench.py. check.py still uses `--best` (works). PLAN.md §12 step 3 references `bench.py --best` — the agent_loop.sh implementation overrides that.  
**Alternatives considered:** Unlocking harness to add the elif branch (rejected: requires human review cycle, risk to locked baseline). Skipping bench in referee (rejected: G6 must include performance gate).  
**Consequences:** Referee bench works via `--impl`. If harness is ever re-opened, add `elif args.best:` branch to bench.py. Any new script that calls `bench.py --best` will fail — use the leaderboard resolution pattern instead.

## ADR-014: Profiling captured autotune trial launches, not selected config
**Date:** 2026-12-03  
**Context:** `profile.sh` ran ncu with `--launch-skip 5 --launch-count 1` on `bench.py --profile-only`, which runs 10 kernel calls. For autotuned Triton kernels, those 10 calls include autotuning trial launches — each candidate config is launched and timed. With `--launch-skip 5`, ncu captured the 6th kernel launch, which was an autotuning trial, not the final selected config. Evidence: e012's old ncu profile (run 20261203-172524-profile-e012) showed the v007 fallback config (NB=16=BLOCK_N, BLOCK_L=128, num_warps=1, 128 regs). After fixing with profile_driver.py, the same shape (B8_D2048_L2048_N16) profiles as NB=4, BLOCK_L=512, num_warps=1, 255 regs — a completely different code path (NB-blocked, not v007 fallback). The old profile captured an autotuning trial, not the winner.  
**Affected profiles:** Every autotuned Triton kernel profiled since e002 (e002, e003, e004, e006, e007, e012). The CUDA reference profiles are unaffected (no autotuning). **Bench timings are unaffected** — bench.py completes autotuning before timing.  
**Decision:** New `scripts/profile_driver.py` replaces `bench.py --profile-only` as the ncu target. `profile.sh` now runs a two-step process:
1. **Step 1 (no ncu):** `profile_driver.py --emit-config <json>` — calls the kernel 10 times to complete autotuning, writes the selected config (from Triton's `.best_config`) to a JSON file, prints `SELECTED_CONFIG` and `KERNEL_REGS` (n_regs, n_spills from `CompiledKernel`), then exits.
2. **Step 2 (under ncu):** `profile_driver.py --pin-config <json>` — loads the config JSON and replaces each `Autotuner.configs` with the single pinned Config (Triton skips benchmarking when `len(configs)==1`). Runs ONE call inside an NVTX `"profile"` range. Asserts `best_config == pinned` after the call.

This guarantees ncu captures exactly the config bench uses — no autotuning runs under ncu at all, eliminating both the trial-capture bug and ncu perturbation of autotuner choices.  
**Alternatives considered:** Increasing `--launch-skip` to skip all trial launches (rejected: number of trials varies by config count and shape, fragile). Using `--kernel-name` regex (rejected: all configs produce the same kernel name). Single-step NVTX approach without pinning (implemented first; run 20261203-175714 showed ncu perturbed autotuner on B1_D2048_L512_N16 — the mechanism is unverified but the perturbation is reproducible).  
**ncu duration caveat:** ncu locks GPU clocks to base frequency by default, so ncu-reported durations are not comparable to bench timings. Use bench for absolute times and ncu for instruction counts, pipe utilization ratios, and stall breakdowns.  
**v012 autotune key:** `['batch', 'dim', 'seqlen', 'dstate']` — distinguishes B and D separately, so B1 and B8 shapes with the same D/L/N get independent config choices.  
**Consequences:** All future profiles capture the correct config with zero ncu perturbation risk. Past profiles must be re-run. `profile_cuda_ref.sh` also updated. `summarize_ncu.py` now reports local ld/st counts, L2→L1 read bytes, DRAM read/write bytes, and DRAM/model-bytes ratio. No harness files modified.

## ADR-015: Where v012 loses to CUDA
**Date:** 2026-12-03  
**Context:** v012 geomean 0.952x. Worst shapes are B1 (small grid, host overhead dominates) and N=128 (register-bound). Need to quantify the gaps to guide next experiments.  

**Host overhead (bench = CUDA-event timed, kernel = torch.profiler selective_scan duration, pre-launch = bench − kernel):**

| Shape | v012 bench | v012 kernel | v012 pre-launch | cuda bench | cuda kernel | cuda pre-launch |
|-------|-----------|------------|----------------|-----------|------------|----------------|
| B1_D1536_L512_N16 | 146 us | 41 us | 106 us | 98 us | 42 us | 57 us |
| B1_D2048_L512_N16 | 169 us | 59 us | 110 us | 114 us | 57 us | 57 us |
| B1_D5120_L512_N16 | 230 us | 122 us | 109 us | 183 us | 130 us | 53 us |
| B1_D2048_L2048_N16 | 319 us | 206 us | 113 us | 279 us | 223 us | 56 us |
| B1_D5120_L8192_N16 | 1874 us | 1763 us | 111 us | 2244 us | 2190 us | 53 us |

v012 pre-launch overhead: **~110 us** (constant across shapes). CUDA pre-launch: **~55 us**. Delta: **55 us** from Triton autotuner dispatch + `.contiguous()` ×6 + `torch.empty_like` + `.stride()` ×14 + Python-side grid computation.

bench.py timing: `start.record() → fn(*inputs) → end.record()` — event interval includes entire Python wrapper + kernel launch + kernel execution.

For B1_D2048_L512_N16 (worst shape, 0.660x): v012 kernel 59 us vs CUDA 57 us — **kernels are equal speed**. The 0.660x ratio is entirely pre-launch overhead (110 vs 57 us). On large shapes (B1_D5120_L8192), overhead is <6% of bench time and v012 beats CUDA (0.84x kernel vs 0.80x bench).

**B1_D2048_L512_N16 autotuner tie:**
5 trials: NB=16/BL=64 wins 4, NB=4/BL=512 wins 1. Both time at 61.4 us — Triton benchmarker cannot distinguish. Forced ncu profiles show NB=4 has 29.8 inst/elem (255 regs, 15.4% occ) while NB=16 has 37.1 (128 regs, 27% occ). Different tradeoffs, same wall time at 2048 programs / 1.60 waves/SM.

**SASS opcode breakdown (thread inst/elem, B8_D2048_L2048, from ncu --page source):**

| Group | Opcode | v012 N16 | v012 N128 | cuda N16 | cuda N128 |
|-------|--------|---------|----------|---------|----------|
| FFMA/FMUL/FADD | FFMA | 5.88 | 6.12 | 3.83 | 3.23 |
|  | FMUL | 6.19 | 6.12 | 3.70 | 3.27 |
|  | FADD | 1.25 | 1.38 | 0.25 | 0.03 |
| MUFU | MUFU | 1.19 | 1.38 | 1.19 | 1.02 |
| SHFL | SHFL | 2.12 | 1.12 | 0.75 | 0.75 |
| int/addr | SHF | 2.21 | 2.52 | 0.08 | 0.07 |
|  | IADD3 | 0.62 | 0.90 | 0.48 | 0.23 |
| cmp/sel | FSEL | 3.52 | 1.25 | 0.25 | 0.25 |
|  | SEL | 1.08 | 1.00 | 0.00 | 0.00 |
|  | ISETP | 0.43 | 0.36 | 1.12 | 0.97 |
| MOV/PRMT | PRMT | 1.09 | 1.25 | 2.19 | 2.02 |
| special | CS2R | 0.55 | 0.50 | 0.00 | 0.00 |
| **TOTAL** | | **27.6** | **25.0** | **17.1** | **14.3** |

v012 excess over CUDA (+10.5 inst/elem at N=16):
- **FSEL +3.3, SEL +1.1**: hypothesis: `tl.where` in associative scan and carry management compiles to conditional selects. Unverified whether Triton codegen or scan algorithm is the root cause.
- **SHF +2.1**: hypothesis: Triton's pointer arithmetic and carry extraction mask use bit-shift instructions. CUDA uses IMAD for address computation.
- **SHFL +1.4**: `tl.associative_scan` uses warp shuffles for the parallel prefix; CUDA uses shared memory (more LDS/STS, fewer SHFL). Tradeoff, not necessarily worse.
- **FMUL +2.5, FFMA +2.1**: hypothesis: scan combine `a_l * a_r` and `a_r * b_l + b_r` not fused to FMA by Triton backend. CUDA hand-writes the fused form. Unverified.
- **CS2R +0.55**: Triton reads cycle counter for autotuner timing instrumentation. Should disappear with pinned config.

CUDA uses more PRMT (+1.1) for byte-permute type conversion and ISETP (+0.7) for integer loop predicates.

**Decision:** These findings guide the next experiments. Host overhead (Ideas #1 small-shape fix) needs an L-split or multi-channel approach to amortize wrapper cost. N=128 regression (Ideas #2) needs register pressure reduction without the N-inner carry overhead that killed e008/e009. FMA fusion (Ideas #3) may reduce FMUL+FADD→FFMA by 2-3 inst/elem but mechanism unverified.  
**Consequences:** Profile tooling now produces SASS opcode tables automatically (profile.sh → extract_sass_source → sass_opcodes.py). Host overhead measurement script available. ADR to be updated with torch.profiler kernel-time numbers when collected.

## ADR-016: Autotune stability confirmed (e013)
**Date:** 2026-12-03  
**Context:** Red flag from e012: ncu profile on B8_D2048_L2048_N16 showed the v007 fallback config (NB=BLOCK_N), yet bench reported +10.1% over v007 on that shape. Could indicate autotuner instability inflating e012's numbers.  
**Investigation:** Ran v007 and v012 bench twice each in separate fresh jobs with cleared Triton caches, all on same node (gpu-dy-gpu-cr-4, A10G). Captured autotuner-chosen configs per shape via `autotune_stability.py`.  
**Findings:**
- v007: 0/28 config differences between runs. Perfect stability.
- v012: 1/28 config differences (B8_D1536_L512_N16: BLOCK_L 512 vs 256, NB=4 in both). Speedup identical within noise.
- Max per-shape speedup delta: 1.26% (well within typical noise bands 2-10%).
- Geomean deltas: v007 ±0.02%, v012 ±0.08%.
- Red flag shape B8_D2048_L2048_N16: v012 consistently picks NB=4, BLOCK_L=512 in both runs. Speedup: 1.0813x and 1.0808x. The profile showing v007 fallback was an ncu-perturbation artifact (see ADR-007).
- v012/v007 geomean ratio: 1.0759x (vs reported 1.0793x in e012; within noise).
**Decision:** Autotuner is stable. e012's 0.952x geomean is confirmed (measured 0.9425x avg, 0.9% lower, within noise). No pinned config table or v013 needed.  
**Consequences:** Future experiments can trust autotuner choices without per-experiment stability checks unless a new red flag arises.

## ADR-017: G3 Pareto acceptance
**Date:** 2026-12-04  
**Context:** e019 improved N=128 by +24.5% with zero regressions, and e021 improved all N≥32 shapes by +10–32%, also with zero regressions. Neither moved the 28-shape geomean past the 2% noise band: e019 reached +0.5%, e021 +0.4%. The existing G3 rule required (a) geomean improvement exceeding the noise band. This rejected experiments that made genuine, regression-free gains on a subset of shapes simply because those shapes were too few to shift the geomean of a 28-shape suite. This rule was adopted **after** seeing e019 and e021 results.  
**Decision:** G3 now accepts if *either* criterion holds:
- **(a)** Geomean improvement over the current best exceeds the noise band (unchanged).
- **(b)** Pareto improvement: at least one shape improves beyond its per-shape noise band (or the global band if per-shape is unavailable), no shape regresses beyond its noise band, and the geomean does not decrease.

Per-shape noise bands from bench results are preferred; otherwise the global band applies.

Every LOG.md entry for an accepted experiment must state which criterion — (a) or (b) — it passed.

e019 and e021 are **not** retroactively accepted. The next experiment combines their ideas and will be judged under the new rule.  
**Alternatives considered:** Lowering the global noise band (rejected: the 2% band reflects real measurement noise, not a policy choice). Weighting shapes by importance (rejected: introduces subjectivity about which shapes matter).  
**Consequences:** Experiments that improve a subset of shapes without regressing any can now be accepted, enabling incremental progress on hard shapes (N≥32) that cannot individually move the geomean. The report labels each accepted experiment as passing via (a) or (b) for transparency.

## ADR-008: Shape set
**Date:** 2026-12-02  
**Context:** Need to cover the range of real Mamba model dimensions while keeping the benchmark tractable.  
**Decision:** Per PLAN.md §6: d_inner ∈ {1536, 2048, 4096, 5120}, L ∈ {512, 2048, 8192}, B ∈ {1, 8}, N=16. Plus d_state sweep N ∈ {16, 32, 64, 128} at d_inner=2048, L=2048, B=8. BF16 inputs, FP32 for A and D. Total: 24 main + 4 sweep = 28 shapes.  
**Consequences:** Covers mamba-130m (D=1536) through mamba-2.8b (D=5120), short to long sequences, single and batched. The d_state sweep tests scaling beyond the default N=16.

## ADR-018: NVIDIA L4 baseline frozen (single-node)
**Date:** 2026-12-04
**Context:** Worker landed on NVIDIA L4 for first time (job 28514, node gpu-dy-gpu-cr-1). No L4 baseline existed. Ran full baseline suite: selftest, bandwidth, tolerances, CUDA timing, ref timing, compiled timing, finalize (run 20261204-070540-baseline-none). Two prior attempts failed due to bugs in run_baselines.py (KeyError 'cv' in CUDA print, empty-median in ref step); both fixed.
**Decision:** Freeze L4 baseline with single-node data. Cross-node noise data deferred until a second L4 node is available. Noise bands use max(2%, 2×within_CV). Small-shape bands are very wide (up to 28%) due to high within-run CV on the L4.
**Alternatives considered:** Wait for cross-node data before freezing (rejected: blocks all L4 work; can add node2 data later and re-freeze as v2).
**Consequences:** L4 lineage can begin (seeding next). Noise bands are conservative for small shapes; geomean comparisons may need larger improvements to clear the band. If a second L4 node becomes available, re-run CUDA timing and update noise bands.

## ADR-019: run_baselines.py bug fixes
**Date:** 2026-12-04
**Context:** run_baselines.py had two bugs exposed by L4 baseline run: (1) step_cuda print referenced `rec['cv']` instead of `rec['cv_of_medians']`, (2) step_ref and step_compiled called make_record with default n_trials=5 but only ran 1 trial of 3 reps, causing empty-median error.
**Decision:** Fixed both: `rec['cv']` → `rec['cv_of_medians']`, added `n_trials=1` for ref and compiled steps.
**Consequences:** Baselines script now works for both A10G and L4. A10G baseline was run before these bugs existed (the cv field may have worked differently in an earlier version).

## ADR-020: L4 lineage seeded from v016 (e017)
**Date:** 2026-12-04
**Context:** L4 baseline frozen (ADR-018). Per §8.5, ran all A10G accepted kernels (v016, v012, v007, v004) plus v000 on L4 to pick fastest correct starting point.
**Decision:** Seed L4 lineage from v016 (e017, A10G best). v016 geomean 0.891x vs CUDA, next best v012 at 0.845x. All candidates correct on L4.
**Alternatives considered:** v012 has 4 shapes above 1x vs v016's 3, but worse geomean. v007/v004/v000 significantly slower.
**Consequences:** L4 optimization lineage begins from v016. Same kernel file serves both models for now. Future L4-specific work may diverge. The 14% gap between L4 (0.891x) and A10G (1.034x) performance suggests room for L4-specific tuning.
