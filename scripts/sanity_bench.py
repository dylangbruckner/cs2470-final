#!/usr/bin/env python3
"""Sanity test: bench CUDA against itself. Paired speedup should be ~1.00."""

import sys
sys.path.insert(0, ".")
from harness.bench import bench_shape, run_cuda, load_peak_bw, get_gpu_model

gpu = get_gpu_model()
peak_bw = load_peak_bw(gpu, allow_missing=True)
print(f"GPU: {gpu}, peak_bw: {peak_bw}")

shapes = [
    {"B": 1, "D": 2048, "L": 512, "N": 16, "dtype": "bf16"},
    {"B": 8, "D": 2048, "L": 2048, "N": 16, "dtype": "bf16"},
    {"B": 8, "D": 4096, "L": 512, "N": 16, "dtype": "bf16"},
]

for s in shapes:
    sk = f"B{s['B']}_D{s['D']}_L{s['L']}_N{s['N']}"
    rec = bench_shape(s, run_cuda, "cuda_self", n_trials=5, n_rep=50,
                      cuda_fn=run_cuda, peak_bw=peak_bw)
    print(f"{sk}: speedup={rec['speedup_vs_cuda_inrun']:.4f} "
          f"[{rec['speedup_min']:.4f}, {rec['speedup_max']:.4f}] "
          f"impl={rec['median_us']:.1f} cuda={rec['cuda_median_us']:.1f} "
          f"cv_impl={rec['cv_of_medians']:.4f} cv_cuda={rec['cuda_cv_of_medians']:.4f}")

print("Done")
