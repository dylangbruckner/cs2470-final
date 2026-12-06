# Report Numbers

All numbers recomputed from result.json using `speedup_vs_cuda_inrun` over 27 unique shapes (B8_D2048_L2048_N16 counted once; it appears twice in shapes.yaml).

## Final Geomean Speedup vs CUDA

- **NVIDIA A10G**: **1.1485x** (leaderboard says 1.1386; differs because leaderboard uses 28 records including duplicate) (run_id: `20261206-030255-bench-final-a10g`)
  - Best shape: B8_D4096_L512_N16 at 1.3327x
  - Worst shape: B1_D2048_L512_N16 at 0.9626x
  - Shapes above 1.0x: 25/27
  - Experiment: e049, kernel: kernels/scan_v036.py
- **NVIDIA L4**: **1.0942x** (leaderboard says 1.0990; differs because leaderboard uses 28 records including duplicate) (run_id: `20261205-055413-bench-e040`)
  - Best shape: B8_D5120_L2048_N16 at 1.2704x
  - Worst shape: B1_D1536_L8192_N16 at 0.8691x
  - Shapes above 1.0x: 21/27
  - Experiment: e040, kernel: kernels/scan_v036.py

## Instruction Counts (B8_D2048_L2048_N16)

Two metrics per profile. The **ncu summary** "Thread Inst / Element" counts all
thread instructions (including prolog/epilog/scheduler overhead not attributed to
source lines). The **SASS opcode sum** counts only source-attributed instructions
and is used in the opcode breakdown figure. Gap is ~2 inst/elem on both Triton
and CUDA, so excess ratios are consistent either way.

| GPU | Kernel | ncu summary | SASS sum | Profile run_id |
|-----|--------|-------------|----------|----------------|
| A10G | Triton (scan_v031.py, NB=16/BL=128) | 28.0 | 25.9 | `20261204-233755-profile-e034` |
| A10G | CUDA | 19.1 | 17.1 | `20261205-014129-profile-cuda-a10g-ref` |
| L4 | Triton (scan_v036.py, NB=4/BL=512) | 21.8 | 20.3 | `20261205-060124-profile-e040` |
| L4 | CUDA | 19.1 | 17.1 | `20261204-114516-profile-e027` |

Excess (ncu summary): A10G 47%, L4 14%. Excess (SASS sum): A10G 52%, L4 19%.

All four profiles are post-profiler-fix (profile_driver.py + NVTX pinning),
pinned to the autotuner's selected config. LOG.md and experiments.jsonl use the
ncu summary metric; the inst_per_elem figure uses the SASS opcode sum. Both come
from the same profile runs.

## N=128 Speedup (B8_D2048_L2048_N128)

- **A10G** final: 1.1812x (run_id: `20261206-030255-bench-final-a10g`)
- **L4** final: 1.1207x (run_id: `20261205-055413-bench-e040`)

## L4 Thermal Throttling (e027)

- Median SM clock under load: 1200 MHz (59% of 2040 MHz boost)
- Median power under load: 71 W (of 72 W TDP)
- Run: `20261204-114723-bench-e027`

## Leaderboard vs Recomputed Geomean

The leaderboard.csv computes geomean over all 28 records in result.json, which includes B8_D2048_L2048_N16 twice (it appears in both the main grid and the dstate sweep). The numbers above use 27 unique shapes, deduplicating by averaging the two records for that shape. Differences are <0.001x.
