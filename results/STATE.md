# STATE.md

## Current Phase
Phase C: Triton kernel development. Harness locked.

## Worker
- Job 27980, node gpu-dy-gpu-cr-1, GPU: NVIDIA A10G
- sbatch runs `exec bash worker.sh`; successor auto-chains via sbatch

## Current Best (NVIDIA A10G)
- e004, scan_v004.py, 0.832x geomean vs CUDA (2.05x over e003, 5.65x over v000)
- run_id: 20261203-102740-bench-e004
- Worst shape B1_D1536_L512_N16 at 0.642x; best B1_D5120_L8192_N16 at 0.981x

## In-Flight Runs
None

## Current Experiment
e007: in_progress, gate G0 pending. Reduce ALU-pipe instructions via unmasked full-chunk loop + pointer hoisting. Parent: e004.

## Last Completed Experiment
- e006: rejected. 0.840x geomean (noise vs e004). Manual FP32 precomputation only removed 3.7% non-fused FP32 (455M→438M); Triton compiler already does CSE. Regs 82→83.
- e005: rejected. 0.833x geomean (noise vs e004). Autotune num_warps {1,2,4} — no help; associative_scan sync kills warp parallelism.
- e004: accepted. 0.832x geomean (2.05x over e003). Chunked L + tl.associative_scan fixed 76% uncoalesced sectors.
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
- ncu (v004 Triton): 82 regs/thread, 33% occupancy, 45% memory SOL, 81% SM, 119 GB/s, 0.02% uncoalesced

## Agent Loop
- PID: 826591 (agent_loop.sh), launched 2026-12-03T00:16:28-05:00
- Max iterations: 10
- Log: results/agent_logs/loop_20261203-0016.log
- systemd-inhibit active (sleep/idle/lid-switch blocked)

## Next Step
e005 showed num_warps tuning does not help. e006 showed Triton compiler already optimizes FP32 ops (CSE). 16 blocks/SM is hardware max on sm_86, so reducing registers alone won't help occupancy. Priority:
1. BLOCK_D > 1 tiling with chunked scan (re-add D tiling on top of v004) — shares B/C loads, fewer programs, more ILP per program. Only structural change that can make progress.
2. Small-shape fix: grid < 80 SMs for small B·D; try 2-4 channels per program or L-split.
3. Tile N for d_state >= 64 — Ideas queue original #4

## Open Questions
- **bench.py --best is broken** (ADR-013): `--best` defined in argparse but missing from if/elif dispatch. check.py --best works. Referee works around it via `--impl` from leaderboard.csv. Fix harness when next unlocked: add `elif args.best:` branch after line 294.
- **summarize_ncu.py fixed**: parser rewritten for ncu 2025.3 `--page details --csv` column format. Stall reasons require `--page raw --csv` re-export from .ncu-rep on cluster (ncu not available locally). profile.sh updated to output to `$RUN_DIR/ncu/` and export raw page. e002/e003 summaries regenerated.
