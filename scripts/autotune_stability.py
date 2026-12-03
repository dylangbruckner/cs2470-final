#!/usr/bin/env python3
"""Autotune stability check: extract configs + time kernel, single process.

Clears Triton cache, runs the kernel on each shape (triggering fresh autotuning),
captures the autotuner's chosen config per shape, and does paired timing vs CUDA.

Usage:
  python -u scripts/autotune_stability.py --impl kernels/scan_v007.py --exp e013 --run-label v007_A
"""

import argparse
import json
import os
import shutil
import sys
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median, stdev

import torch
import yaml

HARNESS_DIR = Path(__file__).resolve().parent.parent / "harness"


def load_shapes():
    with open(HARNESS_DIR / "shapes.yaml") as f:
        cfg = yaml.safe_load(f)
    shapes = []
    main = cfg["main"]
    for D in main["d_inner"]:
        for L in main["L"]:
            for B in main["B"]:
                shapes.append({"B": B, "D": D, "L": L, "N": main["N"], "dtype": main["dtype"]})
    sweep = cfg["dstate_sweep"]
    for N in sweep["N"]:
        shapes.append({"B": sweep["B"], "D": sweep["d_inner"], "L": sweep["L"],
                        "N": N, "dtype": sweep["dtype"]})
    return shapes


def make_inputs(B, D, L, N, dtype_str, device="cuda", seed=42):
    dt = torch.bfloat16 if dtype_str == "bf16" else torch.float32
    g = torch.Generator(device=device).manual_seed(seed)
    u = torch.randn(B, D, L, device=device, dtype=dt, generator=g)
    delta = torch.randn(B, D, L, device=device, dtype=dt, generator=g)
    A = -torch.rand(D, N, device=device, dtype=torch.float32, generator=g)
    B_mat = torch.randn(B, N, L, device=device, dtype=dt, generator=g)
    C = torch.randn(B, N, L, device=device, dtype=dt, generator=g)
    D_vec = torch.randn(D, device=device, dtype=torch.float32, generator=g)
    z = torch.randn(B, D, L, device=device, dtype=dt, generator=g)
    delta_bias = torch.randn(D, device=device, dtype=torch.float32, generator=g)
    return u, delta, A, B_mat, C, D_vec, z, delta_bias


def time_fn(fn, inputs, n_warmup=5, n_rep=50):
    for _ in range(n_warmup):
        fn(*inputs)
    torch.cuda.synchronize()
    l2_flush = torch.empty(32 * 1024 * 1024, device="cuda", dtype=torch.int8)
    times = []
    for _ in range(n_rep):
        l2_flush.zero_()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn(*inputs)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000)  # ms -> us
    del l2_flush
    return times


def get_autotuner_config(kernel_fn, batch, dim, seqlen, dstate):
    """Extract the autotuner's chosen config for a given key."""
    cache = getattr(kernel_fn, 'cache', None)
    if cache is None:
        return None
    # Triton autotuner cache keys are tuples of key param values
    # Key order matches the 'key' list in @triton.autotune
    for k, v in cache.items():
        if isinstance(k, tuple) and len(k) >= 4:
            if k[0] == batch and k[1] == dim and k[2] == seqlen and k[3] == dstate:
                cfg = dict(v.kwargs)
                cfg['num_warps'] = v.num_warps
                cfg['num_stages'] = v.num_stages
                return cfg
    return None


def run_cuda(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    return selective_scan_fn(u, delta, A, B_mat, C, D_vec, z=z,
                            delta_bias=delta_bias, delta_softplus=True)


def clear_triton_cache():
    """Clear Triton compilation and autotuner caches."""
    triton_dir = Path.home() / ".triton"
    if triton_dir.exists():
        for sub in triton_dir.iterdir():
            if sub.is_dir():
                shutil.rmtree(sub, ignore_errors=True)
                print(f"  cleared {sub}")
    print("Triton cache cleared.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", required=True)
    parser.add_argument("--exp", default="e013")
    parser.add_argument("--run-label", default="run")
    parser.add_argument("--n-trials", type=int, default=5)
    parser.add_argument("--n-rep", type=int, default=50)
    args = parser.parse_args()

    gpu_model = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_model}")
    print(f"Impl: {args.impl}")
    print(f"Label: {args.run_label}")

    # Clear Triton cache for fresh autotuning
    print("\nClearing Triton cache...")
    clear_triton_cache()

    # Load kernel module
    spec = spec_from_file_location("impl", args.impl)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    impl_fn = mod.selective_scan_fn

    # Find the autotuned kernel function
    kernel_fn = None
    for name in dir(mod):
        obj = getattr(mod, name)
        if hasattr(obj, 'configs') and hasattr(obj, 'cache'):
            kernel_fn = obj
            print(f"Found autotuned kernel: {name}")
            break
    if kernel_fn is None:
        # Try known names
        for name in ['_selective_scan_fwd_v012', '_selective_scan_fwd_v007',
                      '_selective_scan_fwd_v004']:
            if hasattr(mod, name):
                obj = getattr(mod, name)
                if hasattr(obj, 'configs'):
                    kernel_fn = obj
                    print(f"Found autotuned kernel: {name}")
                    break

    shapes = load_shapes()
    print(f"Shapes: {len(shapes)}\n")

    records = []
    for shape in shapes:
        B, D, L, N = shape['B'], shape['D'], shape['L'], shape['N']
        shape_key = f"B{B}_D{D}_L{L}_N{N}"
        inputs = make_inputs(B, D, L, N, shape['dtype'])

        # Warmup / trigger autotuning
        impl_fn(*inputs)
        torch.cuda.synchronize()

        # Extract config
        config = None
        if kernel_fn is not None:
            import triton
            BLOCK_N = triton.next_power_of_2(N)
            config = get_autotuner_config(kernel_fn, B, D, L, N)
            if config is None:
                # Try with BLOCK_N-based key
                config = get_autotuner_config(kernel_fn, B, D, L, BLOCK_N)

        # Time: ABAB interleaved with CUDA
        impl_trials = []
        cuda_trials = []
        for trial in range(args.n_trials):
            cuda_times = time_fn(run_cuda, inputs, n_rep=args.n_rep)
            impl_times = time_fn(impl_fn, inputs, n_rep=args.n_rep)
            cuda_trials.append(cuda_times)
            impl_trials.append(impl_times)

        impl_meds = [median(t) for t in impl_trials]
        cuda_meds = [median(t) for t in cuda_trials]
        ratios = [c / i if i > 0 else 0 for c, i in zip(cuda_meds, impl_meds)]

        rec = {
            "shape": shape_key,
            "config": config,
            "impl_median_us": round(median(impl_meds), 2),
            "cuda_median_us": round(median(cuda_meds), 2),
            "speedup_vs_cuda": round(median(ratios), 4),
            "speedup_min": round(min(ratios), 4),
            "speedup_max": round(max(ratios), 4),
            "impl_trial_meds": [round(m, 2) for m in impl_meds],
            "cuda_trial_meds": [round(m, 2) for m in cuda_meds],
        }
        records.append(rec)
        cfg_str = json.dumps(config) if config else "?"
        print(f"  {shape_key}: {rec['speedup_vs_cuda']:.4f}x  config={cfg_str}")

    # Compute geomean
    import math
    speedups = [r['speedup_vs_cuda'] for r in records]
    geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups))

    result = {
        "run_label": args.run_label,
        "impl": args.impl,
        "exp_id": args.exp,
        "gpu_model": gpu_model,
        "geomean_speedup_vs_cuda": round(geomean, 4),
        "records": records,
    }

    run_dir = os.environ.get("RUN_DIR", ".")
    out_path = os.path.join(run_dir, "result.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nGeomean: {geomean:.4f}x")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
