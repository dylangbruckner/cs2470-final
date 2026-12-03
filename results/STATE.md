# STATE.md

## Current Phase
Phase C: Triton kernel development. Harness locked.

## Worker
- Job 27980, node gpu-dy-gpu-cr-1, GPU: NVIDIA A10G
- sbatch runs `exec bash worker.sh`; successor auto-chains via sbatch

## Current Best (NVIDIA A10G)
- e002, scan_v002.py, 0.307x geomean vs CUDA (2.08x over v000)
- run_id: 20261203-072255-bench-e002
- 4 shapes regress (B8 large-D): autotune key missing batch

## In-Flight Runs
- 20261203-094306-check-e003 (G1+G2 correctness)
- 20261203-094410-bench-e003 (G1+G3 bench)

## Current Experiment
- e003: add `batch` to autotune key (fix B=8 regressions from e002)
- Gate: G1+G2, G1+G3 (submitted)
- Kernel: kernels/scan_v003.py

## Last Completed Experiment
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
Priority fixes for next experiment:
1. Add `batch` to autotune key to fix 4 regressions
2. Address 76% uncoalesced sectors (dominant bottleneck)
3. Ideas #2 (split L across programs with carry pass) or #3 (tile N for d_state >= 64)

## Open Questions
- **bench.py --best is broken** (ADR-013): `--best` defined in argparse but missing from if/elif dispatch. check.py --best works. Referee works around it via `--impl` from leaderboard.csv. Fix harness when next unlocked: add `elif args.best:` branch after line 294.
- **e002 G3(b) regressions**: 4 shapes regress 33-54% vs e000 (B8_D4096_L512, B8_D4096_L2048, B8_D5120_L512, B8_D5120_L8192). LOG.md justifies as autotune key bug. Human to decide if acceptance stands.
- Human decision: e002 stays accepted despite the 4 regressions; the autotune-key fix is the next experiment and must clear G3(b) against e000.
