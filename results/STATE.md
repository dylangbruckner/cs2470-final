NEEDS HUMAN: Ideas queue exhausted on NVIDIA L4

# STATE.md

## Current Phase
Phase C: Triton kernel development. Harness locked.

## Worker
- Job 29728 (NVIDIA L4, gpu-dy-gpu-cr-173) COMPLETED normally at 2026-12-06T02:28 UTC.
- No active worker.

## Current Best (NVIDIA A10G)
- e049, scan_v036.py, 1.149x geomean vs CUDA (27 unique, in-run, +4.2% over e034)
- run_id: 20261206-030255-bench-final-a10g
- Worst shape B1_D2048_L512_N16 at 0.963x; best B8_D4096_L512_N16 at 1.333x
- 25 of 27 shapes exceed 1.0x vs CUDA

## Current Best (NVIDIA L4)
- e040, scan_v036.py, 1.099x geomean vs CUDA (+4.67% over e029)
- run_id: 20261205-055413-bench-e040
- Worst shape B1_D1536_L8192_N16 at 0.869x; best B8_D5120_L2048_N16 at 1.270x
- 22 of 28 shapes exceed 1.0x vs CUDA

## Current Experiment
None. e049 completed (accepted).

## In-Flight Runs
None

## e029 Referee — CONFIRMED
- L4 referee completed: check 20261205-042944, bench 20261205-043742. Geomean 1.060x (original 1.050x, within noise). G6 passed.

## Last Completed
- e049: ACCEPTED via G3(a). Port of e040 (scan_v036.py) to A10G. Geomean 1.1485x (+4.2% over e034, 27-unique in-run). Referee 1.1526x. 25/27 shapes above 1.0x. run_id: 20261206-030255-bench-final-a10g. New A10G best.
- e048: REJECTED. Last-column extraction via tl.trans (scan_v043.py), L4. Geomean 1.1164x vs best 1.099x (+1.72%, within noise). 4 shapes regress beyond per-shape bands. tl.trans does not change carry codegen. run_id: 20261205-133123-bench-e048.
- e047: REJECTED. Large-N config re-tune (scan_v042.py), L4. Geomean 1.0979x vs best 1.099x (0.999x). Config expansion (NB=32, larger BL) no help; autotuner already near-optimal. run_id: 20261205-120448-bench-e047.
- e046: REJECTED. D-blocking retry (BLOCK_D=2 for B/C sharing), L4. Geomean 1.0979x vs best 1.099x (0.999x). Autotuner never picked BD=2: BL<=128 constraint uncompetitive with BL=512. run_id: 20261205-111920-bench-e046.
- e045: INFO. Autotuner robustness diagnostic, L4. All 3 shapes: autotuner pick = true best (0% gap). Autotuner not a bottleneck. run_id: 20261205-104643-bench-e045.
- e044: REJECTED. Config expansion BLOCK_L={1024,2048} + multi-warp (scan_v040.py), L4. Geomean 1.0839x vs best 1.0990x (-1.4%). 6 shapes regress >2% (worst -9.8%). Inter-warp sync offsets SHFL reduction. run_id: 20261205-102539-bench-e044.
- e043: REJECTED. FFMA fusion of delta+dbias+LOG2E (scan_v039.py), L4. Geomean 1.1001x vs best 1.0990x (+0.26%, within noise). 12 shapes regressed beyond 2% noise band (worst -11.3%). Compiler already handles the pattern. run_id: 20261205-093902-bench-e043.
- e042: REJECTED. Scratch carry for small-N NB-blocked path (scan_v038.py), L4. Geomean 1.0912x vs best 1.0990x (-0.71%). L1 load/store latency offsets FSEL savings. NB=1 configs not preferred. Register-based carry beats scratch at N=16 even on issue-bound L4.
- e041: INCORRECT. tl.reduce with tuple combine does not work in Triton 3.2. Carry extraction via tl.where+tl.sum remains only viable pattern. Attribution analysis: top non-SHF excess sources are FSEL +1.38 (scan+carry), SHFL +1.22, FFMA +1.17, FADD +0.78 — all from associative_scan and carry extraction. Total gap 20.4 vs 17.1 = 3.3 inst/elem.
- e040: ACCEPTED via G3(a). Broadcast strength reduction + boolean carry extraction (scan_v036.py), L4. Geomean 1.099x (+4.67% over e029). inst/elem 22.0 to 20.4 (-7.3%). FMUL -1.11, FFMA -0.88. Boolean tl.where triggers better compiler codegen. New L4 best.
- e039: REJECTED. Port e034 (broadcast strength reduction, scan_v031.py) to L4. Geomean 1.063x vs best 1.050x (+0.68%, within noise). BL=512 amortization makes savings negligible.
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
L4: IDEAS EXHAUSTED. e048 rejected (last untried idea #6). Best still e040 (1.099x, scan_v036.py). Port to A10G pending. Last 7 L4 non-info after e040: e041 incorrect, e042-e044 rej, e046-e048 rej. All 6 Ideas queue items tried or N/A. PAUSE touched. Human must restock Ideas queue.
A10G: e038 paused. Best e034 (1.115x). Last 5 A10G: e034 ACCEPTED, e035 rej, e036 rej, e037 rej, e038 in progress.
A10G final probe: 11 attempts (jobs 29784-29799) all L4. Hold strategy (3 concurrent, nodes cr-7/cr-22/cr-23) also all L4. No A10G nodes in current cluster pool. 2026-12-05.

## Dead Ends (updated)
- tl.reduce with tuple combine: silently wrong in Triton 3.2. Don't retry.
- Scratch carry for small-N NB-blocked path (e042): L1 latency offsets FSEL savings at N=16. Register-based carry mechanisms (2D row-masked or sel-matrix) beat scratch at small BLOCK_N on both A10G (e020) and L4 (e042). Don't retry.
- FFMA fusion of delta+dbias+LOG2E (e043): compiler already handles the pattern. 12 shapes regressed. Parallels e025/e006/e016: arithmetic restructuring the compiler already does is a dead end.
- Multi-warp + larger BLOCK_L config expansion (e044): inter-warp sync in tl.associative_scan offsets SHFL reduction. Autotuning destabilized on B8_D2048 shapes (-9.8%). Combined with e001/e005/e035/e042: all multi-warp, occupancy, and config-expansion approaches are dead ends for this scan kernel.
- D-blocking BLOCK_D>1 (e002 A10G, e011 A10G, e046 L4): 255 reg/thread cap forces BL<=128 when BD=2, but kernel needs BL>=256 for scan amortization. B/C traffic savings cannot compensate. Dead end on both GPUs.

## Attribution Data (A10G, B8_D2048_L2048_N16)
CUDA profile: run 20261205-014129-profile-cuda-a10g-ref. Per-opcode excess vs CUDA:
FFMA +3.36, SHF +2.58 (bf16), FSEL +1.72, FADD +1.37, SHFL +1.13, IADD3 +0.64, FMUL +0.61, FSETP +0.56. Total: 25.9 vs 17.1 inst/elem.

## Open Questions
- **bench.py --best is broken** (ADR-013): `--best` defined in argparse but missing from if/elif dispatch. check.py --best works. Referee works around it via `--impl` from leaderboard.csv. Fix harness when next unlocked: add `elif args.best:` branch after line 294.
- **summarize_ncu.py fixed**: parser rewritten for ncu 2025.3 `--page details --csv` column format. Stall reasons require `--page raw --csv` re-export from .ncu-rep on cluster (ncu not available locally). profile.sh updated to output to `$RUN_DIR/ncu/` and export raw page. e002/e003 summaries regenerated.
- **L4 noise bands**: single-node only. Cross-node data needed when second L4 node available.
