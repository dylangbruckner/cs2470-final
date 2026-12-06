# Oracle Analysis

Per-shape max speedup across all correct bench runs vs current leaderboard.
**Caveat:** max over many noisy runs is biased upward by ~noise_band/2.

## NVIDIA A10G

Current best: **e034** (kernels/scan_v031.py), run `20261204-233148-bench-e034`
Official geomean (28 entries): **1.1143**
Runs analyzed: 43

### 1. Per-shape: leaderboard vs max observed

| Shape | NoiseBand | LB | Max | Delta | MaxExp | MaxKernel | MaxRun |
|-------|----------:|---:|----:|------:|--------|-----------|--------|
| B1_D1536_L2048_N16 | 2.0% | 1.005 | 1.024 | +2.0% | e017 | scan_v016.py | `20261203-201935-bench-e017` | **
| B1_D1536_L512_N16 | 2.0% | 0.980 | 1.000 | +2.0% | e035 | scan_v032.py | `20261205-002835-bench-e035` | **
| B1_D1536_L8192_N16 | 2.0% | 1.065 | 1.137 | +6.8% | e017 | scan_v016.py | `20261203-201935-bench-e017` | **
| B1_D2048_L2048_N16 | 2.0% | 1.015 | 1.047 | +3.2% | e032 | scan_v029.py | `20261204-214422-bench-e032` | **
| B1_D2048_L512_N16 | 2.0% | 0.946 | 0.946 | +0.0% | e034 | scan_v031.py | `20261204-233148-bench-e034` |
| B1_D2048_L8192_N16 | 2.0% | 1.080 | 1.111 | +2.9% | e030 | scan_v027.py | `20261204-202653-bench-e030` | **
| B1_D4096_L2048_N16 | 2.0% | 1.106 | 1.112 | +0.5% | e017 | scan_v016.py | `20261203-201935-bench-e017` | **
| B1_D4096_L512_N16 | 2.0% | 1.120 | 1.121 | +0.2% | e036 | scan_v033.py | `20261205-010324-bench-e036` | **
| B1_D4096_L8192_N16 | 2.0% | 1.174 | 1.181 | +0.6% | e017 | scan_v016.py | `20261203-201935-bench-e017` | **
| B1_D5120_L2048_N16 | 2.0% | 1.160 | 1.161 | +0.0% | e037 | scan_v034.py | `20261205-024148-bench-e037` | **
| B1_D5120_L512_N16 | 2.0% | 1.097 | 1.097 | +0.1% | e036 | scan_v033.py | `20261205-010324-bench-e036` | **
| B1_D5120_L8192_N16 | 2.0% | 1.186 | 1.199 | +1.1% | referee | scan_v016.py | `20261203-203909-bench-referee` | **
| B8_D1536_L2048_N16 | 2.0% | 1.139 | 1.140 | +0.1% | e036 | scan_v033.py | `20261205-010324-bench-e036` | **
| B8_D1536_L512_N16 | 2.0% | 1.221 | 1.221 | +0.0% | e034 | scan_v031.py | `20261204-233148-bench-e034` |
| B8_D1536_L8192_N16 | 2.0% | 1.170 | 1.171 | +0.1% | e036 | scan_v033.py | `20261205-010324-bench-e036` | **
| B8_D2048_L2048_N128 | 2.0% | 1.151 | 1.153 | +0.1% | e037 | scan_v034.py | `20261205-024148-bench-e037` | **
| B8_D2048_L2048_N16 | 2.0% | 1.089 | 1.105 | +1.4% | referee | scan_v016.py | `20261203-203909-bench-referee` | **
| B8_D2048_L2048_N32 | 2.0% | 1.243 | 1.251 | +0.6% | e031 | scan_v028.py | `20261204-210009-bench-e031` | **
| B8_D2048_L2048_N64 | 2.1% | 1.181 | 1.187 | +0.5% | referee | scan_v031.py | `20261204-235251-bench-referee` | **
| B8_D2048_L512_N16 | 2.0% | 1.098 | 1.177 | +7.1% | e030 | scan_v027.py | `20261204-202653-bench-e030` | **
| B8_D2048_L8192_N16 | 2.0% | 1.145 | 1.146 | +0.1% | e035 | scan_v032.py | `20261205-002835-bench-e035` | **
| B8_D4096_L2048_N16 | 2.0% | 1.096 | 1.100 | +0.4% | referee | scan_v031.py | `20261204-235251-bench-referee` | **
| B8_D4096_L512_N16 | 3.5% | 1.273 | 1.274 | +0.1% | e036 | scan_v033.py | `20261205-010324-bench-e036` | **
| B8_D4096_L8192_N16 | 2.0% | 1.137 | 1.137 | +0.0% | e034 | scan_v031.py | `20261204-233148-bench-e034` |
| B8_D5120_L2048_N16 | 2.0% | 1.077 | 1.084 | +0.6% | e035 | scan_v032.py | `20261205-002835-bench-e035` | **
| B8_D5120_L512_N16 | 2.6% | 1.075 | 1.088 | +1.2% | e030 | scan_v027.py | `20261204-202653-bench-e030` | **
| B8_D5120_L8192_N16 | 2.0% | 1.143 | 1.144 | +0.1% | referee | scan_v031.py | `20261204-235251-bench-referee` | **

### 2. Oracle geomean (27 unique shapes)

| Metric | Geomean | vs LB |
|--------|--------:|------:|
| Leaderboard (e034) | 1.1149 | 1.0000x |
| Oracle (per-shape max) | 1.1278 | 1.0116x |
| Conservative oracle | 1.1238 | 1.0079x |

Conservative oracle: shape max counted only when it exceeds LB by more than that shape's noise band.
Bias warning: taking max over N noisy measurements inflates expected value. With 43 runs per shape, bias ~ noise_band * sqrt(2 * ln(43)) / sqrt(43).

### 3. Mixed-result experiments (better AND worse shapes vs parent)

**e002** (parent: e000, verdict: accepted)
  Change: Tile D dimension: each program handles BLOCK_D channels sharing B/C loads. State h[BLOCK_D,BLOCK_N] 
  Gained (N=16): B1_D5120_L8192_N16 (+297.6%), B8_D5120_L2048_N16 (+265.7%), B8_D2048_L2048_N16 (+249.4%), B1_D4096_L8192_N16 (+231.7%), B1_D5120_L2048_N16 (+231.7%)
  Gained (N>16): B8_D2048_L2048_N64 (+238.0%), B8_D2048_L2048_N128 (+184.8%), B8_D2048_L2048_N32 (+179.7%)
  Lost (N=16): B8_D5120_L8192_N16 (-54.2%), B8_D5120_L512_N16 (-50.7%), B8_D4096_L2048_N16 (-39.7%), B8_D4096_L512_N16 (-33.3%)

**e003** (parent: e002, verdict: accepted)
  Change: Add batch to triton.autotune key so B=8 shapes get independently tuned BLOCK_D configs instead of re
  Gained (N=16): B8_D5120_L512_N16 (+639.3%), B8_D4096_L2048_N16 (+490.3%), B8_D4096_L512_N16 (+457.3%), B8_D5120_L8192_N16 (+422.9%), B8_D1536_L512_N16 (+53.9%)
  Lost (N=16): B1_D5120_L2048_N16 (-3.8%)
  Lost (N>16): B8_D2048_L2048_N32 (-3.6%)

**e006** (parent: e004, verdict: rejected)
  Change: Reduce FP32 instruction count by precomputing A_n*LOG2E once per channel (saves BLOCK_N*BLOCK_L mult
  Gained (N=16): B1_D1536_L8192_N16 (+10.8%), B1_D1536_L2048_N16 (+6.4%), B1_D1536_L512_N16 (+4.5%), B8_D2048_L8192_N16 (+4.0%), B1_D5120_L8192_N16 (+3.9%)
  Gained (N>16): B8_D2048_L2048_N128 (+7.4%), B8_D2048_L2048_N64 (+2.5%)
  Lost (N=16): B1_D2048_L8192_N16 (-6.9%), B1_D2048_L2048_N16 (-5.9%), B8_D1536_L2048_N16 (-3.3%), B1_D4096_L2048_N16 (-3.3%), B1_D5120_L2048_N16 (-2.3%)
  Lost (N>16): B8_D2048_L2048_N32 (-5.1%)

**e007** (parent: e004, verdict: accepted)
  Change: Reduce ALU-pipe instructions (hottest pipe 52%, handles int/compare/select/logic = 45.1% of instruct
  Gained (N=16): B1_D1536_L8192_N16 (+9.6%), B1_D4096_L8192_N16 (+9.5%), B8_D1536_L8192_N16 (+8.6%), B8_D2048_L8192_N16 (+8.5%), B8_D1536_L2048_N16 (+8.3%)
  Gained (N>16): B8_D2048_L2048_N32 (+5.0%), B8_D2048_L2048_N64 (+4.2%)
  Lost (N>16): B8_D2048_L2048_N128 (-9.0%)

**e008** (parent: e007, verdict: rejected)
  Change: N-inner loop with 1D associative_scan per state. Load u/delta/z once per L-chunk, loop over N doing 
  Gained (N=16): B8_D5120_L512_N16 (+25.2%), B8_D4096_L512_N16 (+21.9%), B8_D1536_L512_N16 (+12.4%), B1_D5120_L512_N16 (+6.3%), B8_D2048_L512_N16 (+5.5%)
  Lost (N=16): B1_D2048_L8192_N16 (-22.5%), B1_D5120_L2048_N16 (-19.0%), B1_D2048_L2048_N16 (-18.3%), B1_D5120_L8192_N16 (-17.9%), B1_D4096_L2048_N16 (-17.0%)
  Lost (N>16): B8_D2048_L2048_N128 (-2.9%), B8_D2048_L2048_N32 (-2.7%)

**e009** (parent: e007, verdict: rejected)
  Change: CUDA-style N-inner loop with batched 2D scans [NB, BLOCK_L]. Unlike e008 (NB=1, 16 separate 1D scans
  Gained (N=16): B8_D5120_L512_N16 (+8.7%), B8_D4096_L512_N16 (+7.5%), B8_D2048_L512_N16 (+4.8%)
  Gained (N>16): B8_D2048_L2048_N128 (+8.5%)
  Lost (N=16): B1_D4096_L8192_N16 (-23.5%), B1_D4096_L2048_N16 (-23.3%), B8_D1536_L2048_N16 (-18.7%), B1_D5120_L2048_N16 (-18.3%), B1_D2048_L8192_N16 (-18.2%)
  Lost (N>16): B8_D2048_L2048_N32 (-5.6%), B8_D2048_L2048_N64 (-5.3%)

**e010** (parent: e007, verdict: rejected)
  Change: Widen autotune set: BLOCK_L in {32,64,128,256}, num_stages in {1,2,3}. num_stages>1 enables Triton s
  Gained (N=16): B1_D1536_L8192_N16 (+6.0%)
  Lost (N>16): B8_D2048_L2048_N128 (-85.6%), B8_D2048_L2048_N64 (-23.3%)

**e011** (parent: e007, verdict: rejected)
  Change: BLOCK_D tiling on v007 chunked-scan base for B/C load sharing. Small-L shapes load B[N,L] and C[N,L]
  Gained (N=16): B1_D1536_L8192_N16 (+17.1%), B1_D1536_L2048_N16 (+11.2%)
  Gained (N>16): B8_D2048_L2048_N32 (+11.7%)
  Lost (N=16): B1_D2048_L2048_N16 (-5.9%), B1_D2048_L8192_N16 (-5.7%), B1_D2048_L512_N16 (-4.1%), B1_D5120_L512_N16 (-2.9%), B1_D5120_L2048_N16 (-2.3%)
  Lost (N>16): B8_D2048_L2048_N128 (-3.9%)

**e015** (parent: e012, verdict: rejected)
  Change: exp2 trim + EVEN flags. Precompute A_LOG2E = A*LOG2E once per program (saves 1 FMUL per [N,L] elemen
  Gained (N=16): B8_D5120_L512_N16 (+15.5%), B8_D4096_L512_N16 (+14.2%), B8_D2048_L512_N16 (+8.9%), B8_D1536_L512_N16 (+8.0%), B1_D5120_L512_N16 (+2.8%)
  Gained (N>16): B8_D2048_L2048_N128 (+36.7%), B8_D2048_L2048_N64 (+14.1%), B8_D2048_L2048_N32 (+8.0%)
  Lost (N=16): B1_D1536_L8192_N16 (-9.9%), B1_D5120_L8192_N16 (-7.8%), B1_D4096_L8192_N16 (-7.0%), B8_D4096_L8192_N16 (-5.8%), B8_D2048_L2048_N16 (-5.7%)

**e016** (parent: e012, verdict: rejected)
  Change: FMA cleanup: precompute delta_u=delta*u and delta_log2e=delta*LOG2E once per chunk as 1D [BLOCK_L] t
  Gained (N=16): B8_D2048_L512_N16 (+3.7%)
  Lost (N=16): B1_D2048_L8192_N16 (-8.0%), B1_D5120_L2048_N16 (-6.4%), B1_D5120_L8192_N16 (-6.1%), B1_D4096_L2048_N16 (-6.1%), B1_D4096_L8192_N16 (-5.7%)
  Lost (N>16): B8_D2048_L2048_N128 (-11.3%)

**e018** (parent: e017, verdict: rejected)
  Change: Salvage e015: make EVEN_N a tunable constexpr config kwarg instead of heuristic. Autotuner picks EVE
  Gained (N=16): B8_D5120_L512_N16 (+8.1%), B8_D4096_L512_N16 (+7.2%), B8_D1536_L512_N16 (+5.8%), B8_D2048_L512_N16 (+5.1%), B8_D1536_L8192_N16 (+3.0%)
  Gained (N>16): B8_D2048_L2048_N128 (+24.5%)
  Lost (N=16): B1_D4096_L8192_N16 (-5.3%), B1_D5120_L2048_N16 (-2.9%), B1_D5120_L8192_N16 (-2.4%)

**e020** (parent: e017, verdict: rejected)
  Change: Replace sel-matrix carry gather/scatter in NB-blocked path with global scratch buffer (L1-resident).
  Gained (N=16): B8_D5120_L512_N16 (+5.3%)
  Gained (N>16): B8_D2048_L2048_N128 (+31.8%), B8_D2048_L2048_N64 (+15.7%), B8_D2048_L2048_N32 (+9.7%)
  Lost (N=16): B1_D1536_L8192_N16 (-16.7%), B1_D1536_L2048_N16 (-13.9%), B1_D4096_L8192_N16 (-11.8%), B1_D1536_L512_N16 (-10.7%), B8_D4096_L512_N16 (-10.5%)

**e021** (parent: e017, verdict: rejected)
  Change: Conditional scratch buffer: use scratch carry for BLOCK_N>=32 (where sel-matrix is expensive) and se
  Gained (N>16): B8_D2048_L2048_N128 (+31.8%), B8_D2048_L2048_N64 (+15.3%), B8_D2048_L2048_N32 (+9.7%)
  Lost (N=16): B1_D1536_L512_N16 (-6.6%), B1_D2048_L512_N16 (-6.3%), B1_D5120_L512_N16 (-4.0%), B1_D1536_L2048_N16 (-4.0%), B1_D4096_L512_N16 (-3.8%)

**e024-a10g** (parent: e017, verdict: accepted)
  Change: Port e023+e024 (split kernel by dstate + EVEN_N constexpr) from L4 to A10G. Optimizations are archit
  Gained (N=16): B8_D5120_L512_N16 (+9.9%), B8_D4096_L512_N16 (+8.5%), B8_D1536_L512_N16 (+6.5%), B8_D2048_L512_N16 (+5.5%), B8_D1536_L8192_N16 (+3.3%)
  Gained (N>16): B8_D2048_L2048_N128 (+57.3%), B8_D2048_L2048_N64 (+37.3%), B8_D2048_L2048_N32 (+29.7%)
  Lost (N=16): B1_D1536_L8192_N16 (-12.5%), B1_D4096_L8192_N16 (-7.0%), B1_D1536_L2048_N16 (-6.4%), B1_D5120_L8192_N16 (-5.2%), B1_D4096_L2048_N16 (-3.6%)

**e029-a10g** (parent: e024-a10g, verdict: accepted)
  Change: Port e029 (2D carry + log2 fusion) from L4 to A10G. scan_v026.py includes both e028 (log2-domain sof
  Gained (N=16): B8_D4096_L512_N16 (+10.5%), B8_D5120_L512_N16 (+10.1%), B8_D2048_L512_N16 (+8.6%), B1_D1536_L8192_N16 (+8.5%), B8_D1536_L512_N16 (+7.0%)
  Lost (N=16): B8_D4096_L8192_N16 (-3.2%), B8_D4096_L2048_N16 (-3.2%), B8_D1536_L2048_N16 (-2.5%), B8_D5120_L2048_N16 (-2.3%)
  Lost (N>16): B8_D2048_L2048_N32 (-4.1%)

**e030** (parent: e029-a10g, verdict: rejected)
  Change: Add maxnreg={128, 168} config variants to BL=512 small-N configs. On A10G, autotuner picks BL=64/NB=
  Gained (N=16): B8_D2048_L512_N16 (+7.6%), B8_D5120_L512_N16 (+2.9%)
  Lost (N=16): B8_D4096_L512_N16 (-15.8%)
  Lost (N>16): B8_D2048_L2048_N32 (-2.2%)

**e031** (parent: e029-a10g, verdict: rejected)
  Change: Branchless softplus: replace tl.where(delta<=20, log2(1+exp2(x)), x) with max(x,0)+log2(1+exp2(-|x|)
  Gained (N>16): B8_D2048_L2048_N32 (+6.7%)
  Lost (N=16): B1_D1536_L8192_N16 (-3.0%), B1_D4096_L8192_N16 (-2.8%)

**e034** (parent: e029-a10g, verdict: accepted)
  Change: Broadcast strength reduction: precompute sp_u = delta_sp * u_chunk as [BL] element-wise multiply, th
  Gained (N=16): B8_D1536_L2048_N16 (+5.2%), B8_D5120_L2048_N16 (+4.6%), B8_D5120_L8192_N16 (+4.5%), B1_D4096_L8192_N16 (+4.4%), B1_D5120_L8192_N16 (+4.2%)
  Gained (N>16): B8_D2048_L2048_N32 (+6.0%)
  Lost (N=16): B1_D2048_L2048_N16 (-2.7%), B1_D2048_L8192_N16 (-2.3%)

**e035** (parent: e034, verdict: rejected)
  Change: Add num_warps=2 configs for NB==BLOCK_N path in small-N kernel. With 64 threads (vs 32), Triton uses
  Gained (N=16): B1_D1536_L512_N16 (+2.0%)
  Lost (N=16): B1_D2048_L512_N16 (-2.7%)

### 4. Six worst shapes

| Shape | Speedup | B*D | Waves/SM | NoiseBand | CUDA µs | Triton µs | Gap µs |
|-------|--------:|----:|---------:|----------:|--------:|----------:|-------:|
| B1_D2048_L512_N16 | 0.946 | 2048 | 3.20 | 2.0% | 106.5 | 112.6 | +6.1 |
| B1_D1536_L512_N16 | 0.980 | 1536 | 2.40 | 2.0% | 101.4 | 103.4 | +2.0 |
| B1_D1536_L2048_N16 | 1.005 | 1536 | 2.40 | 2.0% | 215.0 | 214.0 | -1.0 |
| B1_D2048_L2048_N16 | 1.015 | 2048 | 3.20 | 2.0% | 274.4 | 270.3 | -4.1 |
| B1_D1536_L8192_N16 | 1.065 | 1536 | 2.40 | 2.0% | 707.6 | 664.5 | -43.0 |
| B8_D5120_L512_N16 | 1.075 | 40960 | 64.00 | 2.6% | 821.2 | 763.9 | -57.4 |

SMs: 80. Config: 127 regs, 32% occupancy, ~8 blocks/SM.
Waves/SM < 1 = tail effect. Small B*D shapes dominated by launch overhead + partial wave.

## NVIDIA L4

Current best: **e040** (kernels/scan_v036.py), run `20261205-055413-bench-e040`
Official geomean (28 entries): **1.0990**
Runs analyzed: 26

### 1. Per-shape: leaderboard vs max observed

| Shape | NoiseBand | LB | Max | Delta | MaxExp | MaxKernel | MaxRun |
|-------|----------:|---:|----:|------:|--------|-----------|--------|
| B1_D1536_L2048_N16 | 10.4% | 1.025 | 1.090 | +6.3% | e048 | scan_v043.py | `20261205-133123-bench-e048` | **
| B1_D1536_L512_N16 | 2.0% | 0.924 | 0.954 | +3.2% | e048 | scan_v043.py | `20261205-133123-bench-e048` | **
| B1_D1536_L8192_N16 | 10.4% | 0.869 | 1.021 | +17.5% | e048 | scan_v043.py | `20261205-133123-bench-e048` | **
| B1_D2048_L2048_N16 | 12.9% | 0.984 | 1.111 | +12.8% | e048 | scan_v043.py | `20261205-133123-bench-e048` | **
| B1_D2048_L512_N16 | 19.8% | 0.960 | 0.960 | +0.0% | e040 | scan_v036.py | `20261205-055413-bench-e040` |
| B1_D2048_L8192_N16 | 10.9% | 0.931 | 1.054 | +13.1% | e048 | scan_v043.py | `20261205-133123-bench-e048` | **
| B1_D4096_L2048_N16 | 17.3% | 1.016 | 1.115 | +9.8% | e048 | scan_v043.py | `20261205-133123-bench-e048` | **
| B1_D4096_L512_N16 | 19.9% | 1.058 | 1.069 | +1.0% | e043 | scan_v039.py | `20261205-093902-bench-e043` | **
| B1_D4096_L8192_N16 | 3.4% | 1.104 | 1.170 | +5.9% | referee | scan_v036.py | `20261205-061631-bench-referee` | **
| B1_D5120_L2048_N16 | 14.8% | 1.105 | 1.136 | +2.8% | e043 | scan_v039.py | `20261205-093902-bench-e043` | **
| B1_D5120_L512_N16 | 25.8% | 1.091 | 1.091 | +0.0% | e040 | scan_v036.py | `20261205-055413-bench-e040` |
| B1_D5120_L8192_N16 | 2.2% | 1.179 | 1.214 | +3.0% | e047 | scan_v042.py | `20261205-120448-bench-e047` | **
| B8_D1536_L2048_N16 | 3.3% | 1.112 | 1.162 | +4.5% | e048 | scan_v043.py | `20261205-133123-bench-e048` | **
| B8_D1536_L512_N16 | 17.8% | 0.932 | 0.958 | +2.7% | e048 | scan_v043.py | `20261205-133123-bench-e048` | **
| B8_D1536_L8192_N16 | 6.7% | 1.198 | 1.224 | +2.2% | referee | scan_v036.py | `20261205-061631-bench-referee` | **
| B8_D2048_L2048_N128 | 2.0% | 1.121 | 1.142 | +1.9% | e048 | scan_v043.py | `20261205-133123-bench-e048` | **
| B8_D2048_L2048_N16 | 4.3% | 1.219 | 1.262 | +3.5% | e040 | scan_v036.py | `20261205-055413-bench-e040` |
| B8_D2048_L2048_N32 | 2.1% | 1.189 | 1.211 | +1.9% | e048 | scan_v043.py | `20261205-133123-bench-e048` | **
| B8_D2048_L2048_N64 | 2.0% | 1.106 | 1.130 | +2.1% | e043 | scan_v039.py | `20261205-093902-bench-e043` | **
| B8_D2048_L512_N16 | 16.6% | 1.027 | 1.036 | +0.8% | e043 | scan_v039.py | `20261205-093902-bench-e043` | **
| B8_D2048_L8192_N16 | 2.8% | 1.244 | 1.262 | +1.4% | e046 | scan_v041.py | `20261205-111920-bench-e046` | **
| B8_D4096_L2048_N16 | 4.0% | 1.258 | 1.275 | +1.4% | e047 | scan_v042.py | `20261205-120448-bench-e047` | **
| B8_D4096_L512_N16 | 27.9% | 1.095 | 1.187 | +8.5% | e042 | scan_v038.py | `20261205-075240-bench-e042` | **
| B8_D4096_L8192_N16 | 2.0% | 1.260 | 1.260 | +0.0% | e040 | scan_v036.py | `20261205-055413-bench-e040` |
| B8_D5120_L2048_N16 | 2.5% | 1.270 | 1.279 | +0.6% | e047 | scan_v042.py | `20261205-120448-bench-e047` | **
| B8_D5120_L512_N16 | 14.0% | 1.155 | 1.222 | +5.8% | e048 | scan_v043.py | `20261205-133123-bench-e048` | **
| B8_D5120_L8192_N16 | 2.0% | 1.259 | 1.259 | +0.0% | e040 | scan_v036.py | `20261205-055413-bench-e040` |

### 2. Oracle geomean (27 unique shapes)

| Metric | Geomean | vs LB |
|--------|--------:|------:|
| Leaderboard (e040) | 1.0935 | 1.0000x |
| Oracle (per-shape max) | 1.1382 | 1.0409x |
| Conservative oracle | 1.1126 | 1.0175x |

Conservative oracle: shape max counted only when it exceeds LB by more than that shape's noise band.
Bias warning: taking max over N noisy measurements inflates expected value. With 26 runs per shape, bias ~ noise_band * sqrt(2 * ln(26)) / sqrt(26).

### 3. Mixed-result experiments (better AND worse shapes vs parent)

**e024** (parent: e023, verdict: accepted)
  Change: EVEN_N constexpr for small-N kernel. At N=16, dstate==BLOCK_N always, so EVEN_N=True eliminates all 
  Gained (N=16): B1_D5120_L2048_N16 (+19.5%), B8_D2048_L8192_N16 (+16.2%), B8_D4096_L8192_N16 (+15.9%), B1_D5120_L8192_N16 (+15.8%), B8_D1536_L2048_N16 (+14.9%)
  Lost (N>16): B8_D2048_L2048_N32 (-3.2%)

**e025** (parent: e024, verdict: rejected)
  Change: Replace a*b+c patterns with explicit tl.math.fma(a,b,c) in scan combine function, carry application 
  Gained (N=16): B8_D2048_L2048_N16 (+4.9%), B1_D4096_L8192_N16 (+4.1%)
  Lost (N=16): B8_D5120_L2048_N16 (-2.9%), B1_D5120_L8192_N16 (-2.6%)

**e026** (parent: e024, verdict: rejected)
  Change: Register cap maxnreg=128 for higher occupancy. ncu reports 255 regs/thread allocated, capping occupa
  Gained (N=16): B1_D1536_L512_N16 (+3.1%)
  Gained (N>16): B8_D2048_L2048_N32 (+2.7%)
  Lost (N=16): B8_D4096_L8192_N16 (-4.9%), B8_D1536_L2048_N16 (-3.7%), B8_D5120_L8192_N16 (-3.3%)

**e029** (parent: e028, verdict: accepted)
  Change: Eliminate sel-matrix carry gather/scatter in NB-blocked path of small-N kernel. Replace single h_car
  Gained (N=16): B1_D5120_L2048_N16 (+15.7%), B1_D1536_L8192_N16 (+13.4%), B8_D2048_L8192_N16 (+5.1%), B1_D5120_L8192_N16 (+4.4%), B8_D1536_L2048_N16 (+3.7%)
  Lost (N=16): B1_D1536_L512_N16 (-4.4%)
  Lost (N>16): B8_D2048_L2048_N32 (-3.0%), B8_D2048_L2048_N64 (-2.0%)

**e039** (parent: e029, verdict: rejected)
  Change: Port e034 (broadcast strength reduction: precompute delta_sp*u before broadcast multiply with B) to 
  Gained (N=16): B8_D5120_L2048_N16 (+3.7%), B1_D5120_L8192_N16 (+3.4%), B1_D1536_L512_N16 (+3.3%), B8_D5120_L8192_N16 (+2.0%)
  Gained (N>16): B8_D2048_L2048_N32 (+4.7%), B8_D2048_L2048_N64 (+4.5%), B8_D2048_L2048_N128 (+4.0%)
  Lost (N=16): B8_D1536_L2048_N16 (-5.0%)

**e043** (parent: e040, verdict: rejected)
  Change: Fuse delta+dbias (FADD) and delta*LOG2E (FMUL) into one FFMA: delta*LOG2E + dbias_log2e. Precompute 
  Gained (N=16): B1_D4096_L8192_N16 (+5.0%), B8_D1536_L2048_N16 (+4.0%)
  Gained (N>16): B8_D2048_L2048_N64 (+2.1%)
  Lost (N=16): B8_D2048_L8192_N16 (-7.8%), B8_D5120_L2048_N16 (-4.4%), B8_D4096_L8192_N16 (-3.9%), B8_D5120_L8192_N16 (-2.4%)

**e044** (parent: e040, verdict: rejected)
  Change: Extend autotune config space with BLOCK_L={1024,2048} paired with num_warps={4,8}. Larger BLOCK_L re
  Gained (N=16): B1_D4096_L8192_N16 (+3.8%)
  Gained (N>16): B8_D2048_L2048_N64 (+2.1%)
  Lost (N=16): B8_D2048_L2048_N16 (-9.5%), B1_D1536_L512_N16 (-2.4%)

**e046** (parent: e040, verdict: rejected)
  Change: D-blocking retry: BLOCK_D=2 shares B/C loads across 2 d-channels in NB-blocked path. On power-capped
  Gained (N=16): B8_D1536_L2048_N16 (+3.5%)
  Lost (N=16): B1_D1536_L512_N16 (-3.6%)

**e048** (parent: e040, verdict: rejected)
  Change: Replace carry extraction tl.where(is_last[None,:], h_all, 0.0) sum axis=1 with tl.trans(h_all) + tl.
  Gained (N=16): B1_D1536_L8192_N16 (+17.5%), B1_D2048_L8192_N16 (+13.1%), B8_D1536_L2048_N16 (+4.5%), B1_D1536_L512_N16 (+3.2%)
  Lost (N=16): B8_D5120_L8192_N16 (-5.3%), B8_D5120_L2048_N16 (-4.9%), B8_D4096_L8192_N16 (-4.3%), B1_D5120_L8192_N16 (-2.8%)

### 4. Six worst shapes

| Shape | Speedup | B*D | Waves/SM | NoiseBand | CUDA µs | Triton µs | Gap µs |
|-------|--------:|----:|---------:|----------:|--------:|----------:|-------:|
| B1_D1536_L8192_N16 | 0.869 | 1536 | 3.31 | 10.4% | 884.3 | 1005.1 | +120.8 |
| B1_D1536_L512_N16 | 0.924 | 1536 | 3.31 | 2.0% | 87.0 | 94.2 | +7.2 |
| B1_D2048_L8192_N16 | 0.931 | 2048 | 4.41 | 10.9% | 1210.4 | 1289.2 | +78.9 |
| B8_D1536_L512_N16 | 0.932 | 12288 | 26.48 | 17.8% | 419.8 | 451.6 | +31.7 |
| B1_D2048_L512_N16 | 0.960 | 2048 | 4.41 | 19.8% | 98.3 | 102.4 | +4.1 |
| B1_D2048_L2048_N16 | 0.984 | 2048 | 4.41 | 12.9% | 324.6 | 326.7 | +2.1 |

SMs: 58. Config: 255 regs (NB=4/BL=512), 16.5% occupancy, ~8 blocks/SM.
Waves/SM < 1 = tail effect. Small B*D shapes dominated by launch overhead + partial wave.

## Notes

- B8_D2048_L2048_N16 appears twice in bench (2 autotuner configs). Official geomean uses all 28; this analysis uses 27 unique shapes.
- L4 noise bands much wider than A10G (up to 28% vs 3.5%) due to thermal throttling. Conservative oracle matters more on L4.
- A10G oracle headroom is small (0.8% conservative) — current kernel near ceiling for existing approaches.
- L4 conservative oracle shows 1.8% headroom, mostly from shapes where e048 (tl.trans carry extraction) won by exploiting run-to-run variance in wide-band shapes.