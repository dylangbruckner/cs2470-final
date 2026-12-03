# STATE.md

## Current Phase
Phase C: Triton kernel development. Harness locked.

## Worker
- Job 27980, node gpu-dy-gpu-cr-1, GPU: NVIDIA A10G
- sbatch runs `exec bash worker.sh`; successor auto-chains via sbatch

## Current Best (NVIDIA A10G)
- e007, scan_v007.py, 0.881x geomean vs CUDA (1.059x over e004, 5.98x over v000)
- run_id: 20261203-122752-bench-e007
- Worst shape B1_D1536_L512_N16 at 0.656x; best B1_D5120_L8192_N16 at 1.063x
- 10 of 28 shapes exceed 1.0x vs CUDA

## Current Experiment
None

## In-Flight Runs
None

## Last Completed Experiment
- e009: rejected. 0.789x geomean (10.4% regression vs v007). Batched N-inner [NB, BLOCK_N] gather/scatter carry worse than both v007 2D and e008 1D. N-inner restructuring conclusively underperforms original 2D scan.
- e008: rejected. 0.827x geomean (6.2% regression vs v007). N-inner loop with 1D scans has higher per-chunk overhead than batched 2D scan. L=512 shapes improved but L=2048/8192 regressed 8-23%.
- e007: accepted. 0.881x geomean (5.9% over e004). Unmasked full-chunk loop + pointer hoisting. Memory concurrency improvement, not ALU reduction.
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
- ncu (v007 Triton): 88 regs/thread, 33% occupancy, 47% memory SOL, 83% SM, 126 GB/s, 0.02% uncoalesced

## Agent Loop
- PID: 826591 (agent_loop.sh), launched 2026-12-03T00:16:28-05:00
- Max iterations: 10
- Log: results/agent_logs/loop_20261203-0016.log
- systemd-inhibit active (sleep/idle/lid-switch blocked)

## Next Step
N-inner restructuring conclusively failed (e008 1D: 0.827x, e009 batched: 0.789x). Drop Ideas queue #1.
Priority for next experiments on v007 base:
1. FMA-friendly combine: write scan combine so a2*b1+b2 compiles to fma (Ideas #2)
2. Small-shape fix: grid < 80 SMs for small B·D; try 2-4 channels per program or L-split (Ideas #3)
3. BLOCK_D > 1 tiling with chunked scan (Ideas #4)

## Open Questions
- **bench.py --best is broken** (ADR-013): `--best` defined in argparse but missing from if/elif dispatch. check.py --best works. Referee works around it via `--impl` from leaderboard.csv. Fix harness when next unlocked: add `elif args.best:` branch after line 294.
- **summarize_ncu.py fixed**: parser rewritten for ncu 2025.3 `--page details --csv` column format. Stall reasons require `--page raw --csv` re-export from .ncu-rep on cluster (ncu not available locally). profile.sh updated to output to `$RUN_DIR/ncu/` and export raw page. e002/e003 summaries regenerated.
