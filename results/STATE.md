# STATE.md

## Current Phase
Phase C: Triton kernel development. Harness locked.

## Worker
- Job 29473, node gpu-dy-gpu-cr-14, GPU: NVIDIA A10G
- sbatch runs `exec bash worker.sh`; successor auto-chains via sbatch

## Current Best (NVIDIA A10G)
- e034, scan_v031.py, 1.115x geomean vs CUDA (+2.1% over e029-a10g)
- run_id: 20261204-233148-bench-e034
- Worst shape B1_D2048_L512_N16 at 0.946x; best B8_D4096_L512_N16 at 1.273x
- 26 of 28 shapes exceed 1.0x vs CUDA

## Current Best (NVIDIA L4)
- e029, scan_v026.py, 1.050x geomean vs CUDA (+4.6% over e028)
- run_id: 20261204-142944-bench-e029
- Worst shape B1_D1536_L512_N16 at 0.820x; best B8_D2048_L8192_N16 at 1.227x
- 19 of 28 shapes exceed 1.0x vs CUDA

## Current Experiment
e037: COMPLETE. REJECTED. Wrapper launch path optimization (scan_v034.py). Geomean 1.1148x vs best 1.1149x (unchanged). Wrapper Python overhead negligible vs Triton JIT dispatch.

## In-Flight Runs
None

## e029 Referee Attempt (blocked — wrong GPU)
- Attempted G6 referee for e029 (L4 best). Worker got A10G (gpu-dy-gpu-cr-14).
- check --best ran scan_v022.py (A10G leaderboard best): ALL PASSED.
- bench scan_v026.py on A10G: geomean 1.094x, 25/27 above 1.0, worst 0.938x, best 1.250x.
  - run_id: 20261204-192210-bench-referee-e029
  - This beats current A10G best (e024-a10g, 1.070x) but was not a controlled e029-a10g experiment (no dedicated check, no gates). Useful A10G data point.
- e029 L4 referee still pending. Must wait for L4 worker.

## Last Completed
- e037: REJECTED. Wrapper launch path optimization (scan_v034.py), A10G. Geomean 1.1148x vs best 1.1149x (unchanged). Pre-launch Python overhead negligible vs Triton JIT dispatch.
- e036: REJECTED. 1D scan per N-state (scan_v033.py), A10G. Geomean 1.1082x vs best 1.1149x (-0.60%). Splitting 2D scan into N×1D scans did not eliminate shared memory overhead.
- e035: REJECTED. num_warps=2 for NB==BLOCK_N path (scan_v032.py), A10G. Geomean 1.1123x vs best 1.1149x (-0.23%). Autotuner did not prefer multi-warp configs.
- e034: ACCEPTED via G3(a). Broadcast strength reduction (scan_v031.py), A10G. Geomean 1.1149x (+2.12% over e029-a10g). Autotuner shifted BL=64→BL=128. FMUL 6.25→4.31, inst/elem 34.3→28.0.
- e033: REJECTED. Load pipelining num_stages=2 (scan_v030.py), A10G. Geomean 1.0873x vs best 1.0917x (0.9966x). Autotuner never preferred num_stages=2. Scan loop compute already hides memory latency.
- e032: REJECTED. 2D register carry for large-N kernel (scan_v029.py), A10G. Geomean 1.0918x vs best 1.0917x (tied). Zero shapes change beyond noise. Scratch buffer L1-resident, register carry adds 2D tensor overhead.
- e031: REJECTED. Branchless softplus (scan_v028.py), A10G. Geomean 1.0918x vs best 1.091x (tied, +0.01%). 2 B1 L=8192 shapes regress -3%. Softplus branch not a productive target.
- e030: REJECTED. maxnreg={128,168} on BL=512 configs, A10G. Geomean 1.087x vs best 1.091x (-0.37%). Autotuner did not prefer maxnreg variants.
- e029-a10g: ACCEPTED via G3(a). Port of e029 (2D carry + log2 fusion) to A10G. Geomean 1.091x (+2.0% over e024-a10g). 26/28 above 1.0x. New A10G best. Mechanism: register reduction 255 to 127, occupancy doubled 16.4% to 32.3%.
- e029: ACCEPTED via G3(b). 2D carry with row-masked gather/scatter. Total inst/elem 23.0 to 22.0. IPC 2.58 to 2.80. Geomean 1.050x (+4.6% over e028). New L4 best. G6 referee pending (needs L4 worker).
- e028: ACCEPTED via G3(b). Log2-domain softplus fusion. FMUL -0.90/elem (6.19 to 5.29). Geomean 1.010x (+1.3% over e024). Port to A10G complete (e029-a10g).
- e027: INFO. L4 diagnosis. Severe thermal throttling confirmed: median SM clock 59% of boost (1200/2040 MHz), temp peaks 84°C. Triton 39% more SASS inst/elem than CUDA at both N16 and N128. Top excess: FMUL +2.49, FFMA +2.05, FSEL +1.27. ABAB interleaving preserves speedup validity. within_CV definition correct.
- e024-a10g: ACCEPTED via G3(a). Port of e023+e024 to A10G. Geomean 1.070x (+3.7% over e017). N>=32 +30-57%. 22/27 above 1.0x. New A10G best. Referee: 1.069x.
- e026: REJECTED. Register cap maxnreg=128 for higher occupancy. Geomean 0.989x (-0.9% vs best). 14/27 above 1.0x (was 16).
- e025: REJECTED. Explicit tl.math.fma in combine/carry/y_acc. Geomean 1.001x (+0.17% over best, within noise). Compiler already fuses a*b+c.
- e024: ACCEPTED via G3(a). EVEN_N constexpr for small-N kernel. Geomean 0.998x (+9.2% over e023). New L4 best, near CUDA parity.

## Baseline Summary (NVIDIA A10G)
- Measured bandwidth: 474.5 GB/s (spec 600)
- CUDA kernel: 14-44% of measured BW; all N≤64 BW-bound, N=128 compute-bound
- Cross-node noise: rel_diff ≤ 1.3%; noise band = max(2%, 2×max(rel_diff, within_cv)); small shapes up to 10.7%
- Tolerances: max-normalized tol 4.8e-3 to 7.3e-3; mean-ratio tol ~2.8e-3 (no floor)
- ncu (CUDA): 128 regs/thread, 33% occupancy, 42% DRAM, no shared memory
- ncu (v007 Triton): 88 regs/thread, 33% occupancy, 47% memory SOL, 83% SM, 126 GB/s, 0.02% uncoalesced

## Baseline Summary (NVIDIA L4)
- Measured bandwidth: 229.85 GB/s (spec 300)
- CUDA kernel: 30-50% of measured BW; all shapes BW-bound
- Noise bands: single-node only, max(2%, 2×within_CV). Small shapes up to 28%.
- Tolerances: max-normalized tol 4.2e-3 to 7.3e-3; mean-ratio tol ~2.8e-3

## Agent Loop
- PID: 826591 (agent_loop.sh), launched 2026-12-03T00:16:28-05:00
- Max iterations: 10
- Log: results/agent_logs/loop_20261203-0016.log
- systemd-inhibit active (sleep/idle/lid-switch blocked)

## Next Step
A10G: e037 rejected (wrapper launch path). Best still e034 (1.115x). Dead ends: scan layout rewrite (e036), maxnreg (e030), num_stages (e033), num_warps (e035), register carry for large-N (e032), branchless softplus (e031), wrapper launch path (e037). Last 5 A10G: e034 ACCEPTED, e035 rej, e036 rej, e037 rej. Remaining: Idea #1 (attribution done — CUDA SASS comparison complete, biggest excess FFMA +3.36, needs algebraic fix), Idea #3 (B1 shape check done — D1536 L8192 regressed 6.3%, action unclear). L4 ports pending (referee + e034 port).

## Attribution Data (A10G, B8_D2048_L2048_N16)
CUDA profile: run 20261205-014129-profile-cuda-a10g-ref. Per-opcode excess vs CUDA:
FFMA +3.36, SHF +2.58 (bf16), FSEL +1.72, FADD +1.37, SHFL +1.13, IADD3 +0.64, FMUL +0.61, FSETP +0.56. Total: 25.9 vs 17.1 inst/elem.

## Open Questions
- **bench.py --best is broken** (ADR-013): `--best` defined in argparse but missing from if/elif dispatch. check.py --best works. Referee works around it via `--impl` from leaderboard.csv. Fix harness when next unlocked: add `elif args.best:` branch after line 294.
- **summarize_ncu.py fixed**: parser rewritten for ncu 2025.3 `--page details --csv` column format. Stall reasons require `--page raw --csv` re-export from .ncu-rep on cluster (ncu not available locally). profile.sh updated to output to `$RUN_DIR/ncu/` and export raw page. e002/e003 summaries regenerated.
- **L4 noise bands**: single-node only. Cross-node data needed when second L4 node available.
