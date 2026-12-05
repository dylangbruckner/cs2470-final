# Small Shapes: Bench vs Kernel-Only vs Pre-Launch Overhead

GPU: NVIDIA A10G (from latest overhead runs)

| Shape | Triton bench (us) | Triton kernel (us) | Triton pre-launch (us) | CUDA bench (us) | CUDA kernel (us) | CUDA pre-launch (us) |
|---|---|---|---|---|---|---|
| B1_D1536_L512_N16 | 111.7 | 36.4 | 75.3 | 110.6 | 44.2 | 66.4 |
| B1_D1536_L8192_N16 | 667.6 | 598.0 | 69.6 | — | — | — |
| B1_D2048_L512_N16 | 117.8 | 53.2 | 64.5 | 104.4 | 54.6 | 49.9 |
| B1_D5120_L8192_N16 | 1932.0 | 1899.3 | 32.7 | 2232.3 | 2174.0 | 58.3 |

**Note:** bench time = kernel time + pre-launch overhead. Pre-launch includes Python wrapper, Triton dispatch, CUDA allocation.
