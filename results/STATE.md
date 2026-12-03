# STATE.md

## Current Phase
Phase C: Triton kernel development. Harness locked.

## Worker
- Job 27980, node gpu-dy-gpu-cr-1, GPU: NVIDIA A10G
- sbatch runs `exec bash worker.sh`; successor auto-chains via sbatch

## Current Best (NVIDIA A10G)
- e003, scan_v003.py, 0.405x geomean vs CUDA (1.32x over e002, 2.75x over v000)
- run_id: 20261203-094410-bench-e003
- No regressions vs e000; worst shape B1_D1536_L8192_N16 at 0.254x

## In-Flight Runs
None

## Current Experiment
None (e003 complete)

## Last Completed Experiment
- e003: accepted. 0.405x geomean (1.32x over e002). Autotune key fix recovered 4 B=8 regressions.
- e002: accepted. 0.307x geomean (2.08x over v000). BLOCK_D tiling. 4 B=8 regressions from autotune key.
- e001: rejected. 0.045x geomean. num_warps=4 wastes threads.
- e000: accepted. 0.147x geomean vs CUDA.

## Baseline Summary (NVIDIA A10G)
- Measured bandwidth: 474.5 GB/s (spec 600)
- CUDA kernel: 14-44% of measured BW; all N≤64 BW-bound, N=128 compute-bound
- Cross-node noise: rel_diff ≤ 1.3%; noise band = max(2%, 2×max(rel_diff, within_cv)); small shapes up to 10.7%
- Tolerances: max-normalized tol 4.8e-3 to 7.3e-3; mean-ratio tol ~2.8e-3 (no floor)
- ncu (CUDA): 128 regs/thread, 33% occupancy, 42% DRAM, no shared memory
- ncu (v002 Triton): 40 regs/thread, 33% occupancy, 84% DRAM throughput but 76% uncoalesced sectors

## Agent Loop
- PID: 826591 (agent_loop.sh), launched 2026-12-03T00:16:28-05:00
- Max iterations: 10
- Log: results/agent_logs/loop_20261203-0016.log
- systemd-inhibit active (sleep/idle/lid-switch blocked)

## Next Step
Priority for next experiment:
1. Address 76% uncoalesced sectors (dominant bottleneck) — Ideas #0 (BLOCK_D per shape for SM utilization) or #1a (per-timestep vector form)
2. Ideas #2 (split L across programs) or #3 (tile N for d_state >= 64)

## Open Questions
- **bench.py --best is broken** (ADR-013): `--best` defined in argparse but missing from if/elif dispatch. check.py --best works. Referee works around it via `--impl` from leaderboard.csv. Fix harness when next unlocked: add `elif args.best:` branch after line 294.
- **summarize_ncu.py fixed**: parser rewritten for ncu 2025.3 `--page details --csv` column format. Stall reasons require `--page raw --csv` re-export from .ncu-rep on cluster (ncu not available locally). profile.sh updated to output to `$RUN_DIR/ncu/` and export raw page. e002/e003 summaries regenerated.
