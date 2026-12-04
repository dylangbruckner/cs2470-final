# STATE.md

## Current Phase
Phase C: Triton kernel development. Harness locked.

## Worker
- Job 28514, node gpu-dy-gpu-cr-1, GPU: NVIDIA L4
- sbatch runs `exec bash worker.sh`; successor auto-chains via sbatch

## Current Best (NVIDIA A10G)
- e017, scan_v016.py, 1.034x geomean vs CUDA (1.090x over e012, 7.02x over v000)
- run_id: 20261203-201935-bench-e017
- Worst shape B8_D2048_L2048_N128 at 0.706x; best B1_D5120_L8192_N16 at 1.189x
- 21 of 28 shapes exceed 1.0x vs CUDA
- First time geomean exceeds 1.0x vs CUDA

## Current Best (NVIDIA L4)
- e024, scan_v022.py, 0.998x geomean vs CUDA (1.092x over e023, near CUDA parity)
- run_id: 20261204-095215-bench-e024
- Worst shape B1_D1536_L512_N16 at 0.818x; best B8_D5120_L2048_N16 at 1.136x
- 16 of 28 shapes exceed 1.0x vs CUDA

## Current Experiment
None (e026 complete)

## In-Flight Runs
None

## Last Completed
- e026: REJECTED. Register cap maxnreg=128 for higher occupancy. Geomean 0.989x (-0.9% vs best). 14/28 above 1.0x (was 16). Higher occupancy did not help; autotuner picked worse configs with register pressure change.
- e025: REJECTED. Explicit tl.math.fma in combine/carry/y_acc. Geomean 1.001x (+0.17% over best, within noise). 3 improved, 3 regressed. Compiler already fuses a*b+c.
- e024: ACCEPTED via G3(a). EVEN_N constexpr for small-N kernel. Geomean 0.998x (+9.2% over e023). N=16 +10.5%. 16/28 shapes above 1.0x. New L4 best, near CUDA parity.
- e023: ACCEPTED via G3(a). Split kernel by dstate (EVEN_N + scratch carry for N>=32). Geomean 0.914x (+2.5% over seed). N=128 +52.5%, N=64 +24.5%, N=32 +21.9%.
- e022: SEEDED. L4 lineage seeded from v016 (e017). Geomean 0.891x vs CUDA. All 5 candidates correct. ADR-020.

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
e026 rejected (maxnreg=128 regressed). Port tasks (e023, e024 to A10G) pending A10G worker. L4 Ideas: #4 (wrapper launch path) or #1b (L4 diagnosis) or #2 (instruction attribution). Register capping not viable — higher occupancy hurts this issue-bound kernel.

## Open Questions
- **bench.py --best is broken** (ADR-013): `--best` defined in argparse but missing from if/elif dispatch. check.py --best works. Referee works around it via `--impl` from leaderboard.csv. Fix harness when next unlocked: add `elif args.best:` branch after line 294.
- **summarize_ncu.py fixed**: parser rewritten for ncu 2025.3 `--page details --csv` column format. Stall reasons require `--page raw --csv` re-export from .ncu-rep on cluster (ncu not available locally). profile.sh updated to output to `$RUN_DIR/ncu/` and export raw page. e002/e003 summaries regenerated.
- **L4 noise bands**: single-node only. Cross-node data needed when second L4 node available.
