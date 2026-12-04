# STATE.md

## Current Phase
Phase C: Triton kernel development. Harness locked.

## Worker
- Job 28514, node gpu-dy-gpu-cr-1, GPU: NVIDIA L4
- sbatch runs `exec bash worker.sh`; successor auto-chains via sbatch

## Current Best (NVIDIA A10G)
- e024-a10g, scan_v022.py, 1.070x geomean vs CUDA (+3.7% over e017)
- run_id: 20261204-162156-bench-e024-a10g
- Worst shape B1_D2048_L512_N16 at 0.911x; best B8_D2048_L2048_N32 at 1.224x
- 22 of 27 shapes exceed 1.0x vs CUDA
- N>=32 shapes all above 1.0x (N128: 1.110x, was 0.706x)

## Current Best (NVIDIA L4)
- e028, scan_v025.py, 1.010x geomean vs CUDA (+1.3% over e024)
- run_id: 20261204-130154-bench-e028
- Worst shape B1_D1536_L8192_N16 at 0.794x; best B8_D2048_L2048_N16 at 1.192x
- 16 of 28 shapes exceed 1.0x vs CUDA

## Current Experiment
e029: 2D carry with row-masked gather/scatter (Idea #2 fix). scan_v026.py. Gate: G3 (bench submitted, run 20261204-142944-bench-e029).

## In-Flight Runs
None

## Last Completed
- e028: ACCEPTED via G3(b). Log2-domain softplus fusion. FMUL -0.90/elem (6.19 to 5.29). Geomean 1.010x (+1.3% over e024). 7 shapes improved beyond noise, 0 regressed. New L4 best. Port to A10G queued.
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
e028 complete (accepted). Log2 fusion removed 0.90 FMUL/elem. Remaining FMUL excess ~1.59/elem from associative_scan combine. Next: Idea #3 (maxnreg sweep — config-only superset for small-N BL=512) or Idea #5 (scan layout rewrite to cut SHFL 2.12/elem). Port e028 to A10G queued.

## Open Questions
- **bench.py --best is broken** (ADR-013): `--best` defined in argparse but missing from if/elif dispatch. check.py --best works. Referee works around it via `--impl` from leaderboard.csv. Fix harness when next unlocked: add `elif args.best:` branch after line 294.
- **summarize_ncu.py fixed**: parser rewritten for ncu 2025.3 `--page details --csv` column format. Stall reasons require `--page raw --csv` re-export from .ncu-rep on cluster (ncu not available locally). profile.sh updated to output to `$RUN_DIR/ncu/` and export raw page. e002/e003 summaries regenerated.
- **L4 noise bands**: single-node only. Cross-node data needed when second L4 node available.
