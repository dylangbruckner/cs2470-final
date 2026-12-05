# Report Numbers

All numbers recomputed from result.json using `speedup_vs_cuda_inrun` over 27 unique shapes (B8_D2048_L2048_N16 counted once; it appears twice in shapes.yaml).

## Final Geomean Speedup vs CUDA

- **NVIDIA A10G**: **1.1151x** (run_id: `20261204-233148-bench-e034`)
  - Best shape: B8_D4096_L512_N16 at 1.2732x
  - Worst shape: B1_D2048_L512_N16 at 0.9455x
  - Shapes above 1.0x: 25/27
  - Experiment: e034, kernel: kernels/scan_v031.py
- **NVIDIA L4**: **1.0942x** (leaderboard says 1.0990; differs because leaderboard uses 28 records including duplicate) (run_id: `20261205-055413-bench-e040`)
  - Best shape: B8_D5120_L2048_N16 at 1.2704x
  - Worst shape: B1_D1536_L8192_N16 at 0.8691x
  - Shapes above 1.0x: 21/27
  - Experiment: e040, kernel: kernels/scan_v036.py

## Instruction Counts (B8_D2048_L2048_N16)

- **A10G**: Triton 25.9 vs CUDA 17.1 inst/elem (52% excess) (profiles: `20261204-233755-profile-e034`, `20261205-014129-profile-cuda-a10g-ref`)
- **L4**: Triton 20.3 vs CUDA 17.1 inst/elem (19% excess) (profiles: `20261205-060124-profile-e040`, `20261204-114516-profile-e027`)

## N=128 Speedup (B8_D2048_L2048_N128)

- **A10G** final: 1.1509x (run_id: `20261204-233148-bench-e034`)
- **L4** final: 1.1207x (run_id: `20261205-055413-bench-e040`)

## L4 Thermal Throttling (e027)

- Median SM clock under load: 1200 MHz (59% of 2040 MHz boost)
- Median power under load: 71 W (of 72 W TDP)
- Run: `20261204-114723-bench-e027`

## Leaderboard vs Recomputed Geomean

The leaderboard.csv computes geomean over all 28 records in result.json, which includes B8_D2048_L2048_N16 twice (it appears in both the main grid and the dstate sweep). The numbers above use 27 unique shapes, deduplicating by averaging the two records for that shape. Differences are <0.001x.
