#!/usr/bin/env python3
"""Benchmarking harness for selective scan implementations.

Usage:
  python harness/bench.py --impl kernels/scan_v000.py --kind bench --exp e001
  python harness/bench.py --best --kind bench --exp e001
  python harness/bench.py --profile-only --impl kernels/scan_v000.py
  python harness/bench.py --cuda-only --kind baseline --exp none
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from statistics import median

import torch
import yaml

HARNESS_DIR = Path(__file__).parent
REPO_DIR = HARNESS_DIR.parent
RESULTS_DIR = REPO_DIR / "results"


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
        shapes.append({"B": sweep["B"], "D": sweep["d_inner"], "L": sweep["L"], "N": N, "dtype": sweep["dtype"]})
    return shapes


def load_gpu_specs(gpu_model):
    with open(HARNESS_DIR / "gpus.yaml") as f:
        gpus = yaml.safe_load(f)
    key = gpu_model.replace(" ", "_")
    return gpus.get(key, {})


def load_peak_bw(gpu_model, allow_missing=False):
    key = gpu_model.replace(" ", "_")
    peak_path = RESULTS_DIR / "baselines" / key / "peak.json"
    if peak_path.exists():
        with open(peak_path) as f:
            return json.load(f).get("measured_bandwidth_gbps")
    if allow_missing:
        return None
    print(f"ERROR: {peak_path} not found. Run 'python -u scripts/run_baselines.py bandwidth' first.")
    sys.exit(1)


def get_gpu_model():
    return torch.cuda.get_device_name(0)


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


def bytes_model(B, D, L, N, dtype_str):
    elem = 2 if dtype_str == "bf16" else 4
    return (4 * B * D * L * elem +
            2 * B * N * L * elem +
            D * N * 4 +
            D * 4)


def run_cuda(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    return selective_scan_fn(u, delta, A, B_mat, C, D_vec, z=z,
                            delta_bias=delta_bias, delta_softplus=True)


def run_ref_fp32(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    from mamba_ssm.ops.selective_scan_interface import selective_scan_ref
    return selective_scan_ref(u.float(), delta.float(), A, B_mat.float(), C.float(), D_vec,
                             z=z.float(), delta_bias=delta_bias, delta_softplus=True)


def run_ref_compiled(u, delta, A, B_mat, C, D_vec, z, delta_bias, _fn=[None]):
    from mamba_ssm.ops.selective_scan_interface import selective_scan_ref
    if _fn[0] is None:
        _fn[0] = torch.compile(selective_scan_ref)
    return _fn[0](u.float(), delta.float(), A, B_mat.float(), C.float(), D_vec,
                  z=z.float(), delta_bias=delta_bias, delta_softplus=True)


def time_fn(fn, inputs, n_warmup=5, n_rep=50):
    """Time a function using CUDA events, with L2 flush."""
    # Warmup
    for _ in range(n_warmup):
        fn(*inputs)
    torch.cuda.synchronize()

    # Flush L2 by allocating + touching large buffer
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


def bench_shape(shape, impl_fn, impl_name, n_trials=5, n_rep=50,
                cuda_fn=None, peak_bw=None):
    """Benchmark one shape, optionally interleaved ABAB with CUDA.

    Stores trials nested: trials_us = [[n_rep] × n_trials].
    Paired speedup computed per-trial: ratio_t = cuda_median_t / impl_median_t.
    """
    B, D, L, N, dtype_str = shape["B"], shape["D"], shape["L"], shape["N"], shape["dtype"]
    inputs = make_inputs(B, D, L, N, dtype_str)
    bmin = bytes_model(B, D, L, N, dtype_str)

    impl_trials = []   # [[n_rep], [n_rep], ...]
    cuda_trials = []

    for trial in range(n_trials):
        if cuda_fn is not None:
            cuda_times = time_fn(cuda_fn, inputs, n_rep=n_rep)
            impl_times = time_fn(impl_fn, inputs, n_rep=n_rep)
            cuda_trials.append([round(t, 2) for t in cuda_times])
        else:
            impl_times = time_fn(impl_fn, inputs, n_rep=n_rep)
        impl_trials.append([round(t, 2) for t in impl_times])

    # Per-trial medians
    impl_trial_meds = [median(trial) for trial in impl_trials]
    all_impl_flat = [t for trial in impl_trials for t in trial]
    med_us = median(all_impl_flat)
    sorted_us = sorted(all_impl_flat)
    p10_us = sorted_us[max(0, len(sorted_us) // 10)]
    p90_us = sorted_us[min(len(sorted_us) - 1, 9 * len(sorted_us) // 10)]

    from statistics import stdev as _stdev
    cv_meds = _stdev(impl_trial_meds) / median(impl_trial_meds) if len(impl_trial_meds) > 1 and median(impl_trial_meds) > 0 else 0

    gbps = bmin / (med_us * 1e-6) / 1e9 if med_us > 0 else 0
    pct_bw = (gbps / peak_bw * 100) if peak_bw else 0

    record = {
        "impl": impl_name,
        "shape": shape,
        "median_us": round(med_us, 2),
        "p10_us": round(p10_us, 2),
        "p90_us": round(p90_us, 2),
        "trial_medians_us": [round(m, 2) for m in impl_trial_meds],
        "cv_of_medians": round(cv_meds, 6),
        "trials_us": impl_trials,
        "n_trials": n_trials,
        "n_reps": len(all_impl_flat),
        "bytes_min": bmin,
        "gbps": round(gbps, 2),
        "pct_measured_bw": round(pct_bw, 1),
    }

    if cuda_trials:
        cuda_trial_meds = [median(trial) for trial in cuda_trials]
        all_cuda_flat = [t for trial in cuda_trials for t in trial]
        cuda_med = median(all_cuda_flat)
        cuda_cv = _stdev(cuda_trial_meds) / median(cuda_trial_meds) if len(cuda_trial_meds) > 1 and median(cuda_trial_meds) > 0 else 0

        # Paired speedup: per-trial ratio
        ratios = [cm / im if im > 0 else 0 for cm, im in zip(cuda_trial_meds, impl_trial_meds)]

        record["cuda_median_us"] = round(cuda_med, 2)
        record["cuda_trial_medians_us"] = [round(m, 2) for m in cuda_trial_meds]
        record["cuda_cv_of_medians"] = round(cuda_cv, 6)
        record["cuda_trials_us"] = cuda_trials
        record["speedup_vs_cuda_inrun"] = round(median(ratios), 4)
        record["speedup_min"] = round(min(ratios), 4)
        record["speedup_max"] = round(max(ratios), 4)

    return record


def bench_all_impls(shapes, impls_dict, n_trials=5, n_rep=50, peak_bw=None):
    """Benchmark multiple implementations on all shapes."""
    records = []
    for shape in shapes:
        shape_str = f"B={shape['B']} D={shape['D']} L={shape['L']} N={shape['N']}"
        for name, fn in impls_dict.items():
            print(f"  {name} {shape_str}...", end=" ", flush=True)
            rec = bench_shape(shape, fn, name, n_trials=n_trials, n_rep=n_rep, peak_bw=peak_bw)
            print(f"{rec['median_us']:.1f} us ({rec['gbps']:.1f} GB/s)")
            records.append(rec)
    return records


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--impl", type=str)
    group.add_argument("--best", action="store_true")
    group.add_argument("--cuda-only", action="store_true")
    group.add_argument("--all-baselines", action="store_true")
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--kind", type=str, default="bench")
    parser.add_argument("--exp", type=str, default="none")
    parser.add_argument("--n-trials", type=int, default=5)
    parser.add_argument("--n-rep", type=int, default=50)
    parser.add_argument("--output", type=str, help="Path to write result.json")
    args = parser.parse_args()

    gpu_model = get_gpu_model()
    print(f"GPU: {gpu_model}")
    specs = load_gpu_specs(gpu_model)
    # Baseline runs create peak.json; all other runs require it
    is_baseline = args.kind == "baseline" or args.all_baselines or args.cuda_only
    peak_bw = load_peak_bw(gpu_model, allow_missing=is_baseline or args.profile_only)
    if peak_bw:
        print(f"Measured bandwidth: {peak_bw:.1f} GB/s")
    elif is_baseline:
        print(f"Spec bandwidth: {specs.get('spec_bandwidth_gbps', '?')} GB/s (baseline run, peak not yet measured)")

    shapes = load_shapes()
    print(f"Shapes: {len(shapes)}")

    if args.profile_only:
        # Just run a few iterations for ncu profiling
        inputs = make_inputs(8, 2048, 2048, 16, "bf16")
        if args.impl:
            from importlib.util import spec_from_file_location, module_from_spec
            spec = spec_from_file_location("impl", args.impl)
            mod = module_from_spec(spec)
            spec.loader.exec_module(mod)
            fn = mod.selective_scan_fn
        else:
            fn = run_cuda
        for _ in range(10):
            fn(*inputs)
        torch.cuda.synchronize()
        print("profile-only: done")
        return

    if args.all_baselines:
        impls = {
            "ref_fp32": run_ref_fp32,
            "ref_bf16": lambda *a: run_ref_fp32(*a),  # same fn, BF16 inputs upcast
            "ref_compiled": run_ref_compiled,
            "cuda": run_cuda,
        }
        records = bench_all_impls(shapes, impls, n_trials=args.n_trials,
                                   n_rep=args.n_rep, peak_bw=peak_bw)
    elif args.cuda_only:
        records = []
        for shape in shapes:
            shape_str = f"B={shape['B']} D={shape['D']} L={shape['L']} N={shape['N']}"
            print(f"  cuda {shape_str}...", end=" ", flush=True)
            rec = bench_shape(shape, run_cuda, "cuda", n_trials=args.n_trials,
                              n_rep=args.n_rep, peak_bw=peak_bw)
            print(f"{rec['median_us']:.1f} us ({rec['gbps']:.1f} GB/s)")
            records.append(rec)
    elif args.impl:
        from importlib.util import spec_from_file_location, module_from_spec
        spec = spec_from_file_location("impl", args.impl)
        mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        impl_fn = mod.selective_scan_fn
        records = []
        for shape in shapes:
            shape_str = f"B={shape['B']} D={shape['D']} L={shape['L']} N={shape['N']}"
            print(f"  {args.impl} {shape_str}...", end=" ", flush=True)
            rec = bench_shape(shape, impl_fn, args.impl, n_trials=args.n_trials,
                              n_rep=args.n_rep, cuda_fn=run_cuda, peak_bw=peak_bw)
            print(f"{rec['median_us']:.1f} us ({rec['gbps']:.1f} GB/s, "
                  f"{rec.get('speedup_vs_cuda_inrun', 0):.3f}x vs CUDA)")
            records.append(rec)
    else:
        print("Specify --impl, --best, --cuda-only, or --all-baselines")
        sys.exit(1)

    # Build result.json
    run_dir = os.environ.get("RUN_DIR", ".")
    result = {
        "schema_version": 2,
        "run_id": os.environ.get("RUN_ID", ""),
        "kind": args.kind,
        "exp_id": args.exp,
        "gpu_model": gpu_model,
        "env_drift": False,
        "records": records,
    }

    out_path = args.output or os.path.join(run_dir, "result.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
